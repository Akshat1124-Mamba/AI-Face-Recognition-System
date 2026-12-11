import numpy as np
from django.core.management.base import BaseCommand
from employees.models import Employee, FaceSample
from employees.face_engine import bytes_to_embedding

class Command(BaseCommand):
    help = 'Recalibrate EER cleanly and output Tier A/B re-enrollment targets.'

    def handle(self, *args, **options):
        emp_vectors = {}
        tier_a = []
        tier_b_contaminated = []
        tier_b_undersampled = []
        clean = []

        for emp in Employee.objects.filter(is_active=True):
            samples = FaceSample.objects.filter(employee=emp, is_active=True)
            vectors = []
            for s in samples:
                if s.embedding:
                    try:
                        raw = bytes(s.embedding) if isinstance(s.embedding, memoryview) else s.embedding
                        vec = bytes_to_embedding(raw)
                        if vec.shape[0] == 512:
                            vectors.append(vec)
                    except Exception:
                        pass
            
            # Tier classification
            health_status = 'CLEAN'
            if len(vectors) < 2:
                tier_a.append((emp.emp_code, emp.name, len(vectors)))
                health_status = 'TIER_A'
            else:
                matrix = np.vstack(vectors)
                mean_vec = np.mean(matrix, axis=0)
                norm = np.linalg.norm(mean_vec)
                centroid = mean_vec / norm if norm > 1e-10 else mean_vec
                sims = [float(np.dot(centroid, v)) for v in vectors]
                intra_min = min(sims)
                
                if len(vectors) < 5 or intra_min < 0.70:
                    if intra_min < 0.70:
                        tier_b_contaminated.append((emp.emp_code, emp.name, len(vectors), intra_min))
                        health_status = 'TIER_B_CONTAMINATED'
                    else:
                        tier_b_undersampled.append((emp.emp_code, emp.name, len(vectors), intra_min))
                        health_status = 'TIER_B_UNDERSAMPLED'
                else:
                    clean.append((emp.emp_code, emp.name, len(vectors), intra_min))
            
            # Save the calculated health tier back to the employee
            emp.enrollment_health = health_status
            emp.save(update_fields=['enrollment_health'])

            if len(vectors) >= 2:
                emp_vectors[emp.emp_code] = vectors

        # Print Tier A
        self.stdout.write("=== TIER A: URGENT RE-ENROLLMENT (<2 samples) ===")
        for emp_code, name, count in sorted(tier_a):
            self.stdout.write(f"  {emp_code} | {name} | Samples: {count}")
            
        # Print Tier B
        self.stdout.write("\n=== TIER B: CONTAMINATED (Remove bad samples, then top up if needed) ===")
        for emp_code, name, count, spread in sorted(tier_b_contaminated):
            self.stdout.write(f"  {emp_code} | {name} | Samples: {count} | Spread (min sim): {spread:.3f}")
            
        self.stdout.write("\n=== TIER B: UNDERSAMPLED (Add 3-6 more diverse poses, keep existing) ===")
        for emp_code, name, count, spread in sorted(tier_b_undersampled):
            self.stdout.write(f"  {emp_code} | {name} | Samples: {count} | Spread (min sim): {spread:.3f}")
            
        self.stdout.write(f"\nTotal Tier A: {len(tier_a)}")
        self.stdout.write(f"Total Tier B (Contaminated): {len(tier_b_contaminated)}")
        self.stdout.write(f"Total Tier B (Undersampled): {len(tier_b_undersampled)}")
        self.stdout.write(f"Total Clean:  {len(clean)}")

        self.stdout.write("\n=== RECALIBRATION: CLEAN vs DIRTY ===")
        # Calculate EER for Full Set
        def run_calib(emp_vecs_subset):
            genuine = []
            impostor = []
            codes = list(emp_vecs_subset.keys())
            for code in codes:
                vecs = emp_vecs_subset[code]
                for i in range(len(vecs)):
                    for j in range(i+1, len(vecs)):
                        genuine.append(float(np.dot(vecs[i], vecs[j])))
            for i in range(len(codes)):
                for j in range(i+1, len(codes)):
                    impostor.append(float(np.dot(emp_vecs_subset[codes[i]][0], emp_vecs_subset[codes[j]][0])))
            
            if not genuine or not impostor:
                return 0.0
            
            gen_arr = np.array(genuine)
            imp_arr = np.array(impostor)
            best_eer = 1.0
            best_thr = 0.0
            for thr in np.arange(0.20, 0.85, 0.025):
                far = np.mean(imp_arr >= thr)
                frr = np.mean(gen_arr < thr)
                if abs(far - frr) < best_eer:
                    best_eer = abs(far - frr)
                    best_thr = thr
            return best_thr
            
        full_eer = run_calib(emp_vectors)
        
        # Clean vectors only
        clean_codes = {c for c, _, _, _ in clean}
        clean_vectors = {c: v for c, v in emp_vectors.items() if c in clean_codes}
        clean_eer = run_calib(clean_vectors)
        
        self.stdout.write(f"Full Dataset EER Point Approx:  {full_eer:.3f}")
        self.stdout.write(f"Clean Dataset EER Point Approx: {clean_eer:.3f}")
        self.stdout.write(f"GAP (Distortion):               {abs(clean_eer - full_eer):.3f}")

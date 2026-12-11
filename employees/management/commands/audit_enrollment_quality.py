from django.core.management.base import BaseCommand
import numpy as np
from employees.models import Employee, FaceSample
from employees.face_engine import bytes_to_embedding

class Command(BaseCommand):
    help = 'Audit enrollment quality (sample count, spread)'

    def handle(self, *args, **options):
        employees = Employee.objects.filter(is_active=True)
        
        self.stdout.write("=== Enrollment Quality Audit ===")
        self.stdout.write("Code | Name | Samples | Min Similarity (Spread)")
        self.stdout.write("-" * 50)
        
        warnings = 0
        for emp in employees:
            samples = list(FaceSample.objects.filter(employee=emp, is_active=True))
            if not samples:
                self.stdout.write(f"{emp.emp_code} | {emp.name} | 0 | N/A (WARNING: No samples)")
                warnings += 1
                continue
                
            vectors = []
            for s in samples:
                if s.embedding:
                    try:
                        raw = bytes(s.embedding) if isinstance(s.embedding, memoryview) else s.embedding
                        vec = bytes_to_embedding(raw)
                        vectors.append(vec)
                    except Exception:
                        pass
                        
            if not vectors:
                self.stdout.write(f"{emp.emp_code} | {emp.name} | {len(samples)} | N/A (WARNING: Embeddings missing)")
                warnings += 1
                continue
                
            matrix = np.vstack(vectors)
            mean_vec = np.mean(matrix, axis=0)
            norm = np.linalg.norm(mean_vec)
            centroid = mean_vec / norm if norm > 1e-10 else mean_vec
            
            sims = [float(np.dot(centroid, v)) for v in vectors]
            intra_min = min(sims)
            
            warn = ""
            if len(vectors) < 5:
                warn = " (WARNING: Low sample count)"
                warnings += 1
            elif intra_min < 0.70:
                warn = " (WARNING: Poor quality/high spread)"
                warnings += 1
                
            self.stdout.write(f"{emp.emp_code} | {emp.name} | {len(vectors)} | {intra_min:.3f}{warn}")
            
        self.stdout.write("-" * 50)
        self.stdout.write(f"Total active employees: {employees.count()}")
        self.stdout.write(f"Employees flagged: {warnings}")

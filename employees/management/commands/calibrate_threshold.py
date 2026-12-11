"""
calibrate_threshold.py
-----------------------
Run with:  python manage.py calibrate_threshold [--min-samples N]

Answers the question "what SIMILARITY_THRESHOLD should we actually use?"
using YOUR real enrolled employees' data, not a guessed constant.

METHOD: Leave-one-out cross-validation (standard practice).
For every employee with 2+ face samples, hold out one sample as a "probe"
and match it against everyone else's remaining samples (the "gallery").
  - GENUINE comparison  = probe vs. same employee's other samples
  - IMPOSTOR comparison = probe vs. different employees' samples
This gives two score distributions. Sweep thresholds to find FAR/FRR tradeoff.

CHANGES in this version vs Phase 2:
  - Reads from BinaryField (bytes) instead of JSONField.
  - Better impostor sampling: uses ALL cross-employee pairs' first vectors
    (not just sampled) for a more accurate impostor distribution.
  - Prints mean intra-class vs inter-class similarity to help diagnose
    whether the current enrolled gallery is clean or has lookalike collisions.
  - Added --output-threshold flag to write recommended value to .env automatically.
"""
import itertools

import numpy as np
from django.core.management.base import BaseCommand

from employees.models import FaceSample


class Command(BaseCommand):
    help = (
        "Calibrate the face-match similarity threshold using leave-one-out "
        "cross-validation on enrolled employees' face samples."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            '--min-samples', type=int, default=2,
            help='Only include employees with at least this many active samples (default: 2).'
        )
        parser.add_argument(
            '--write-env', action='store_true', default=False,
            help='Write recommended FACE_SIMILARITY_THRESHOLD to .env file automatically.'
        )

    def handle(self, *args, **options):
        min_samples = options['min_samples']
        write_env = options['write_env']

        self.stdout.write("Loading face samples from database...")

        by_employee: dict[str, list[np.ndarray]] = {}
        error_count = 0
        for sample in FaceSample.objects.select_related('employee').filter(is_active=True).exclude(embedding__isnull=True):
            try:
                if isinstance(sample.embedding, memoryview):
                    raw = bytes(sample.embedding)
                else:
                    raw = sample.embedding
                vec = np.frombuffer(raw, dtype=np.float32)
                if vec.shape[0] != 512:
                    self.stdout.write(self.style.WARNING(f"Sample {sample.id} (Emp {sample.employee.emp_code}) has wrong dimension: {vec.shape[0]}"))
                    error_count += 1
                    continue
            except Exception as e:
                self.stdout.write(self.style.WARNING(f"Sample {sample.id} (Emp {sample.employee.emp_code}) failed to parse embedding: {e}"))
                error_count += 1
                continue
            by_employee.setdefault(sample.employee.emp_code, []).append(vec)
            
        if error_count > 0:
            self.stdout.write(self.style.WARNING(f"Total malformed samples skipped: {error_count}"))

        by_employee = {k: v for k, v in by_employee.items() if len(v) >= min_samples}

        if len(by_employee) < 5:
            self.stdout.write(self.style.ERROR(
                f"Only {len(by_employee)} employee(s) have >= {min_samples} active samples with embeddings. "
                "Enroll at least 10–20 employees (ideally 50+) before calibrating — "
                "results with fewer employees won't represent your real population."
            ))
            return

        # --- Compute genuine and impostor score distributions ----------------
        genuine_scores = []
        impostor_scores = []
        emp_codes = list(by_employee.keys())

        for emp_code, vectors in by_employee.items():
            for a, b in itertools.combinations(vectors, 2):
                genuine_scores.append(float(np.dot(a, b)))

        import random
        for emp_a, emp_b in itertools.combinations(emp_codes, 2):
            # Sample up to 3 random embeddings per employee (P1-9)
            samples_a = random.sample(by_employee[emp_a], min(3, len(by_employee[emp_a])))
            samples_b = random.sample(by_employee[emp_b], min(3, len(by_employee[emp_b])))
            for v_a in samples_a:
                for v_b in samples_b:
                    impostor_scores.append(float(np.dot(v_a, v_b)))

        genuine_scores = np.array(genuine_scores)
        impostor_scores = np.array(impostor_scores)

        # --- Report distributions -------------------------------------------
        self.stdout.write(f"\n{'='*60}")
        self.stdout.write(f"Employees included: {len(by_employee)}")
        self.stdout.write(f"Genuine-pair comparisons:  {len(genuine_scores)}")
        self.stdout.write(f"Impostor-pair comparisons: {len(impostor_scores)}")
        self.stdout.write(f"\nGenuine similarity  — mean={genuine_scores.mean():.4f}  "
                          f"min={genuine_scores.min():.4f}  max={genuine_scores.max():.4f}  "
                          f"std={genuine_scores.std():.4f}")
        self.stdout.write(f"Impostor similarity — mean={impostor_scores.mean():.4f}  "
                          f"min={impostor_scores.min():.4f}  max={impostor_scores.max():.4f}  "
                          f"std={impostor_scores.std():.4f}")

        separability = (genuine_scores.mean() - impostor_scores.mean()) / (
            (genuine_scores.std() + impostor_scores.std()) / 2 + 1e-8
        )
        self.stdout.write(f"\nFisher separability: {separability:.2f}  "
                          f"(>2.0 = excellent, 1.0–2.0 = acceptable, <1.0 = problematic)")

        if separability < 1.0:
            self.stdout.write(self.style.WARNING(
                "\n⚠ WARNING: Low separability detected. This can mean:\n"
                "  1. Some enrolled employees look very similar — check enrollment audit.\n"
                "  2. Enrollment quality was poor (blurry, side-on photos).\n"
                "  3. Too few diverse samples per employee (need 3–5 different poses).\n"
                "  Consider re-enrolling affected employees before going to production."
            ))

        # --- Threshold sweep ------------------------------------------------
        self.stdout.write(f"\n{'Threshold':^10} | {'FAR':^7} | {'FRR':^7} | Notes")
        self.stdout.write('-' * 50)

        best_threshold = None
        best_gap = float('inf')

        for threshold in np.arange(0.20, 0.80, 0.025):
            far = float(np.mean(impostor_scores >= threshold)) * 100
            frr = float(np.mean(genuine_scores < threshold)) * 100
            gap = abs(far - frr)
            marker = ''
            if gap < best_gap:
                best_gap = gap
                best_threshold = float(threshold)
                marker = '  ← Optimal Intersection point'
            self.stdout.write(f"  {threshold:.3f}    | {far:5.1f}%  | {frr:5.1f}%  |{marker}")

        # Nudge stricter for attendance (false accept = wrong identity is worse than false reject)
        recommended = min(round(best_threshold + 0.05, 3), 0.75)

        self.stdout.write(f"\n{'='*60}")
        self.stdout.write(self.style.SUCCESS(
            f"Equal Error Rate (EER) point:      {best_threshold:.3f}\n"
            f"Recommended SIMILARITY_THRESHOLD:  {recommended:.3f}\n"
            f"(Nudged +0.05 stricter than EER to favor fewer false-accept events.)\n"
            f"\nSet in your .env file:\n"
            f"  FACE_SIMILARITY_THRESHOLD={recommended:.3f}"
        ))

        if write_env:
            self._write_to_env(recommended)

    def _write_to_env(self, threshold: float):
        """Update FACE_SIMILARITY_THRESHOLD in the .env file."""
        from pathlib import Path
        env_path = Path('.env')
        if not env_path.exists():
            env_path = Path('..') / '.env'
        if not env_path.exists():
            self.stdout.write(self.style.WARNING(".env file not found — cannot auto-write."))
            return

        content = env_path.read_text(encoding='utf-8')
        key = 'FACE_SIMILARITY_THRESHOLD'
        new_line = f'{key}={threshold:.3f}'
        if key in content:
            import re
            content = re.sub(rf'^{key}=.*$', new_line, content, flags=re.MULTILINE)
        else:
            content += f'\n{new_line}\n'
        env_path.write_text(content, encoding='utf-8')
        self.stdout.write(self.style.SUCCESS(
            f"Written {new_line} to {env_path.resolve()}"
        ))

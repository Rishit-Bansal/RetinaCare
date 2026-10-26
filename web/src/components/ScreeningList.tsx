import { Link } from 'react-router-dom';
import { ChevronRight } from 'lucide-react';
import type { Screening } from '../api/types';
import { formatDate, formatWeeks } from '../lib/format';
import { DecisionBadge } from './DecisionBadge';
import { DemoTag } from './ui';

function photoCount(n: number): string {
  return `${n} photo${n === 1 ? '' : 's'}`;
}

/**
 * List of screenings with their summary decision badge; each row opens the result. Results from the untrained
 * STUB models carry a "Demo — not trained" tag next to the badge.
 */
export function ScreeningList({ screenings, showBaby = true }: { screenings: Screening[]; showBaby?: boolean }) {
  return (
    <ul className="space-y-2" data-testid="screening-list">
      {screenings.map((s) => (
        <li key={s.id}>
          <Link
            to={`/screenings/${encodeURIComponent(s.id)}`}
            className="card flex min-h-[4.5rem] items-center gap-4 p-4 transition-shadow hover:shadow-lift"
          >
            <div className="min-w-0 flex-1">
              <p className="truncate font-semibold text-ink">
                {showBaby ? (s.patient?.babyCode ?? 'Baby') : formatDate(s.date)}
              </p>
              <p className="text-sm text-muted">
                {showBaby && <>{formatDate(s.date)} · </>}
                PMA {formatWeeks(s.pmaWeeks)} · {photoCount(s.images.length)}
              </p>
            </div>
            <div className="flex shrink-0 flex-col items-end gap-1">
              {s.summaryDecision ? (
                <DecisionBadge code={s.summaryDecision} />
              ) : (
                <span className="text-sm text-muted">No result yet</span>
              )}
              {s.demoMode && <DemoTag />}
            </div>
            <ChevronRight aria-hidden="true" className="hidden h-5 w-5 shrink-0 text-muted sm:block" />
          </Link>
        </li>
      ))}
    </ul>
  );
}

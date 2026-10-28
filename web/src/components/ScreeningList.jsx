import { Link } from 'react-router-dom';
import { formatDate, formatWeeks } from '../lib/format';
import { DecisionBadge } from './DecisionBadge';
import { ChevronRight } from './Icons';
import { DemoTag } from './ui';

function photoCount(n) {
  return `${n} photo${n === 1 ? '' : 's'}`;
}

/**
 * List of screenings with their summary decision badge; each row opens the result. Results from the untrained
 * STUB models carry a "Demo — not trained" tag next to the badge.
 */
export function ScreeningList({ screenings, showBaby = true }) {
  return (
    <ul className="screening-list" data-testid="screening-list">
      {screenings.map((s) => (
        <li key={s.id}>
          <Link to={`/screenings/${encodeURIComponent(s.id)}`} className="card screening-row">
            <div className="screening-row-main">
              <p className="screening-row-title">{showBaby ? (s.patient?.babyCode ?? 'Baby') : formatDate(s.date)}</p>
              <p className="text-sm muted">
                {showBaby && <>{formatDate(s.date)} · </>}
                PMA {formatWeeks(s.pmaWeeks)} · {photoCount(s.images.length)}
              </p>
            </div>
            <div className="screening-row-status">
              {s.summaryDecision ? <DecisionBadge code={s.summaryDecision} /> : <span className="text-sm muted">No result yet</span>}
              {s.demoMode && <DemoTag />}
            </div>
            <ChevronRight className="icon muted hide-on-phone" />
          </Link>
        </li>
      ))}
    </ul>
  );
}

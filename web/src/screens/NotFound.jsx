import { ButtonLink } from '../components/Button';
import { LayoutDashboard } from '../components/Icons';
import { PageHeader, Panel } from '../components/ui';
import '../styles/forms.css';

/** Unknown address: says so plainly and offers the way back to the dashboard. */
export default function NotFound() {
  return (
    <div className="not-found">
      <PageHeader title="Page not found" subtitle="There is no page at this address. It may have moved, or the link may be incomplete." />
      <Panel>
        <div className="stack">
          <p>Use the sidebar to open another section, or go back to the dashboard.</p>
          <div>
            <ButtonLink to="/" icon={<LayoutDashboard className="icon" />}>
              Go to the dashboard
            </ButtonLink>
          </div>
        </div>
      </Panel>
    </div>
  );
}

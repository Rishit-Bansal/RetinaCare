import { ButtonLink } from '../components/Button';
import { Home } from '../components/Icons';
import { PageHeading } from '../components/ui';

export default function NotFound() {
  return (
    <div className="page-sm stack-lg center">
      <PageHeading title="Page not found" subtitle="We did not find this page.">
        Page not found
      </PageHeading>
      <ButtonLink to="/" size="lg" icon={<Home className="icon" />}>
        Go to home
      </ButtonLink>
    </div>
  );
}

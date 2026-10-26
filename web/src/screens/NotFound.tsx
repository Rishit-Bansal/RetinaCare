import { Home } from 'lucide-react';
import { ButtonLink } from '../components/Button';
import { PageHeading } from '../components/ui';

export default function NotFound() {
  return (
    <div className="mx-auto max-w-md space-y-6 text-center">
      <PageHeading title="Page not found" subtitle="We did not find this page.">
        Page not found
      </PageHeading>
      <ButtonLink to="/" size="lg" icon={<Home aria-hidden="true" className="h-5 w-5" />}>
        Go to home
      </ButtonLink>
    </div>
  );
}

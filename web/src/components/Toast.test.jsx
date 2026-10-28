import { describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { ToastProvider, useToast } from './Toast';

function Trigger() {
  const { notify } = useToast();
  return <button onClick={() => notify('Photo replaced', 'Checked again.')}>show</button>;
}

describe('<ToastProvider>', () => {
  it('closes after 5 s, but not while the pointer is over the notifications', () => {
    vi.useFakeTimers();
    try {
      render(<ToastProvider><Trigger /></ToastProvider>);
      fireEvent.click(screen.getByText('show'));
      const region = screen.getByRole('region', { name: 'Notifications' });
      fireEvent.mouseEnter(region);
      act(() => vi.advanceTimersByTime(8000));
      expect(screen.getByText('Photo replaced')).toBeInTheDocument();
      fireEvent.mouseLeave(region);
      act(() => vi.advanceTimersByTime(5100));
      expect(screen.queryByText('Photo replaced')).not.toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });
});

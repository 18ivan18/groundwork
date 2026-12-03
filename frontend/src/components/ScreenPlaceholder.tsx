import { PageHeader } from "@/components/PageHeader";
import { CARD } from "@/components/states";

interface ScreenPlaceholderProps {
  title: string;
  /** The milestone that builds the screen, such as "M9". */
  milestone: string;
  description: string;
}

/** A routed screen that a later milestone builds. */
export function ScreenPlaceholder({ title, milestone, description }: ScreenPlaceholderProps) {
  return (
    <>
      <PageHeader title={title} description={description} />
      <div className={`${CARD} p-5 text-muted-foreground`}>
        This screen is built in milestone <span className="font-mono">{milestone}</span>.
      </div>
    </>
  );
}

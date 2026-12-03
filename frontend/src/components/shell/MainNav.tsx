import { Link } from "@tanstack/react-router";

import { useIsAdmin } from "@/app/user";

import { NAV_SECTIONS, SETTINGS_ITEM, type NavItem } from "./navItems";

const LINK =
  "flex min-h-9 items-center gap-2.5 rounded-lg px-2.5 font-medium text-secondary-foreground no-underline hover:bg-muted focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-primary";
const ACTIVE = "bg-chip text-primary hover:bg-chip";

function NavLink({ item }: { item: NavItem }) {
  const Icon = item.icon;
  return (
    <Link to={item.to} className={LINK} activeProps={{ className: ACTIVE }}>
      <Icon className="size-4 flex-none" aria-hidden="true" />
      {item.label}
    </Link>
  );
}

/** The left navigation. Lab and Admin are shown only to members of `admin`. */
export function MainNav() {
  const isAdmin = useIsAdmin() === true;
  return (
    <nav
      aria-label="Main"
      className="flex flex-[0_0_220px] flex-col gap-0.5 border-r bg-card px-2.5 py-4"
    >
      {NAV_SECTIONS.filter((section) => isAdmin || !section.adminOnly).map((section) => (
        <div key={section.heading ?? "main"} className="flex flex-col gap-0.5">
          {section.heading && (
            <h2 className="mx-2.5 mt-3.5 mb-1 text-[11px] font-semibold tracking-[0.06em] text-muted-foreground uppercase">
              {section.heading}
            </h2>
          )}
          {section.items.map((item) => (
            <NavLink key={item.to} item={item} />
          ))}
        </div>
      ))}
      <div className="mt-auto" />
      <NavLink item={SETTINGS_ITEM} />
    </nav>
  );
}

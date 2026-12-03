import { useQuery } from "@tanstack/react-query";
import { Check, ChevronDown } from "lucide-react";
import { DropdownMenu } from "radix-ui";

import { getUsers } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import { useCurrentUser, useMe } from "@/app/user";

function GroupChip({ group }: { group: string }) {
  return (
    <span className="inline-flex items-center rounded-full bg-chip px-2 py-0.5 font-mono text-[11px] font-medium whitespace-nowrap text-primary">
      {group}
    </span>
  );
}

function Avatar({ name }: { name: string }) {
  return (
    <span
      aria-hidden="true"
      className="inline-flex size-6 flex-none items-center justify-center rounded-full bg-chip text-xs font-semibold text-primary"
    >
      {name.charAt(0).toUpperCase()}
    </span>
  );
}

/**
 * Who the app acts as, with their groups (development only: authentication is the X-User
 * header, D23). Choosing another user clears every cached response.
 */
export function UserSwitcher() {
  const { userId, switchUser } = useCurrentUser();
  const me = useMe();
  const users = useQuery({ queryKey: queryKeys.users(), queryFn: getUsers, staleTime: Infinity });
  const name = me.data?.display_name ?? userId;
  const groups = me.data?.groups ?? [];

  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger
        aria-label={`Switch user: ${name}`}
        className="flex min-h-9 items-center gap-2 rounded-lg border border-input bg-card px-2.5 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
      >
        <Avatar name={name} />
        <span className="font-semibold">{name}</span>
        {groups.map((group) => (
          <GroupChip key={group} group={group} />
        ))}
        <ChevronDown className="size-3.5" aria-hidden="true" />
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content
          align="end"
          sideOffset={6}
          className="z-50 min-w-[260px] rounded-lg border bg-card p-1 shadow-lg"
        >
          <DropdownMenu.Label className="px-2.5 py-1.5 text-[11px] font-semibold tracking-[0.06em] text-muted-foreground uppercase">
            Act as
          </DropdownMenu.Label>
          <DropdownMenu.RadioGroup value={userId} onValueChange={switchUser}>
            {(users.data ?? []).map((user) => (
              <DropdownMenu.RadioItem
                key={user.user_id}
                value={user.user_id}
                className="flex min-h-9 cursor-pointer items-center gap-2 rounded-md px-2.5 py-1.5 outline-none data-[highlighted]:bg-muted"
              >
                <Avatar name={user.display_name} />
                <span className="flex min-w-0 flex-1 flex-col">
                  <span className="font-medium">{user.display_name}</span>
                  <span className="flex flex-wrap gap-1">
                    {user.groups.map((group) => (
                      <GroupChip key={group} group={group} />
                    ))}
                  </span>
                </span>
                <DropdownMenu.ItemIndicator>
                  <Check className="size-4 text-primary" aria-hidden="true" />
                </DropdownMenu.ItemIndicator>
              </DropdownMenu.RadioItem>
            ))}
          </DropdownMenu.RadioGroup>
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}

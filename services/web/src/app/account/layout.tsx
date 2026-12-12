import { Backstage } from "@/components/backstage";

export default function AccountLayout({ children }: LayoutProps<"/account">) {
  return <Backstage>{children}</Backstage>;
}

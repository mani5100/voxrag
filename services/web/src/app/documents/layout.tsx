import { Backstage } from "@/components/backstage";

export default function DocumentsLayout({ children }: LayoutProps<"/documents">) {
  return <Backstage>{children}</Backstage>;
}

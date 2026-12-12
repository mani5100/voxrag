import type { Metadata } from "next";
import { AccountSettings } from "@/components/account/account-settings";

export const metadata: Metadata = { title: "Your account" };

export default function AccountPage() {
  return (
    <>
      <h1 className="type-said text-4xl text-ink">Your account</h1>
      <AccountSettings />
    </>
  );
}

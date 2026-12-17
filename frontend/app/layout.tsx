import type { Metadata } from "next";
import "./globals.css";
import { Nav } from "./components/Nav";

export const metadata: Metadata = {
  title: "Signal Desk — stocks & NIFTY 50",
  description:
    "Stock analysis plus a NIFTY 50 desk: walk-forward forecasts, Monte Carlo, options strategy lab, earnings-call and management analysis.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="font-sans bg-base text-ink">
        <Nav />
        {children}
      </body>
    </html>
  );
}

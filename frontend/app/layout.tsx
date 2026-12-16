import type { Metadata } from "next";
import { JetBrains_Mono, Space_Grotesk } from "next/font/google";
import "./globals.css";
import { Nav } from "./components/Nav";

const mono = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "700"],
  variable: "--font-mono",
});

const sans = Space_Grotesk({
  subsets: ["latin"],
  weight: ["400", "500", "700"],
  variable: "--font-sans",
});

export const metadata: Metadata = {
  title: "Signal Desk — stocks & NIFTY 50",
  description:
    "Stock analysis plus a NIFTY 50 desk: walk-forward forecasts, Monte Carlo, options strategy lab, earnings-call and management analysis.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className={`${mono.variable} ${sans.variable} font-sans bg-base text-ink`}>
        <Nav />
        {children}
      </body>
    </html>
  );
}

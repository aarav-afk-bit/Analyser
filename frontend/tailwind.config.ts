import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        base: "#0A0D12",
        panel: "#11151C",
        panel2: "#151A22",
        line: "#1F2733",
        ink: "#E6E9EF",
        muted: "#7C8798",
        faint: "#4A5566",
        bull: "#3DDC8A",
        bear: "#FF6B5D",
        amber: "#F2A93C",
      },
      fontFamily: {
        mono: ["var(--font-mono)", "ui-monospace", "SFMono-Regular", "monospace"],
        sans: ["var(--font-sans)", "ui-sans-serif", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
};
export default config;

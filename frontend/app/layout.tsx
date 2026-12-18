import "./globals.css";
import ThemeRegistry from "./components/ThemeRegistry";

export const metadata = {
  title: "PairWise",
  description: "Match mentees with mentors by major and shared extracurriculars.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <ThemeRegistry>{children}</ThemeRegistry>
      </body>
    </html>
  );
}

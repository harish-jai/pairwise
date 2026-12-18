import { Suspense } from "react";
import { Box, CircularProgress, Container, Typography } from "@mui/material";
import ClientHome from "./components/ClientHome";

export default function Home() {
  return (
    <Box sx={{ minHeight: "100vh" }}>
      <Box component="header" sx={{ borderBottom: 1, borderColor: "divider", bgcolor: "background.paper" }}>
        <Container maxWidth="lg" sx={{ py: 2, display: "flex", alignItems: "center", gap: 1.25 }}>
          <Box sx={{
            width: 30, height: 30, borderRadius: 2, bgcolor: "primary.main", color: "primary.contrastText",
            display: "grid", placeItems: "center", fontWeight: 800, fontSize: 15,
          }}>P</Box>
          <Typography variant="subtitle1" fontWeight={700} sx={{ letterSpacing: "-0.01em" }}>PairWise</Typography>
        </Container>
      </Box>

      <Container maxWidth="lg" component="main" sx={{ py: { xs: 4, md: 6 } }}>
        <Box sx={{ mb: 4, maxWidth: 640 }}>
          <Typography variant="h4" component="h1" gutterBottom>Match mentees with mentors</Typography>
          <Typography variant="body1" color="text.secondary">
            Upload your lists and PairWise finds the best overall assignment: same major first, then the most shared
            extracurriculars, without going over any mentor&apos;s capacity.
          </Typography>
        </Box>

        <Suspense fallback={<Box sx={{ display: "grid", placeItems: "center", py: 8 }}><CircularProgress /></Box>}>
          <ClientHome />
        </Suspense>
      </Container>
    </Box>
  );
}

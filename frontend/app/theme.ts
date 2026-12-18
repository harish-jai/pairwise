"use client";
import { createTheme } from "@mui/material/styles";

export const theme = createTheme({
    palette: {
        mode: "light",
        primary: { main: "#0F766E", light: "#CCEBE7", dark: "#0B5A54", contrastText: "#FFFFFF" },
        success: { main: "#15803D", light: "#DCFCE7" },
        warning: { main: "#B45309", light: "#FEF3C7" },
        error: { main: "#B91C1C", light: "#FEE2E2" },
        background: { default: "#F6F7F9", paper: "#FFFFFF" },
        text: { primary: "#111827", secondary: "#5B6472" },
        divider: "#E3E6EB",
    },
    shape: { borderRadius: 10 },
    typography: {
        fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif',
        h4: { fontWeight: 700, letterSpacing: "-0.02em" },
        h6: { fontWeight: 650, letterSpacing: "-0.01em" },
        subtitle2: { fontWeight: 600 },
        button: { textTransform: "none", fontWeight: 600 },
        overline: { fontWeight: 700, letterSpacing: "0.08em" },
    },
    components: {
        MuiCard: { defaultProps: { variant: "outlined" } },
        MuiButton: { defaultProps: { disableElevation: true } },
        MuiTableCell: {
            styleOverrides: {
                head: { fontWeight: 600, color: "#5B6472", backgroundColor: "#FAFBFC" },
            },
        },
        MuiTab: { styleOverrides: { root: { textTransform: "none", fontWeight: 600, minHeight: 44 } } },
        MuiTabs: { styleOverrides: { root: { minHeight: 44 } } },
    },
});

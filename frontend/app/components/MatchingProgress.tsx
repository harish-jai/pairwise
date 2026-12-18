"use client";
import { useEffect, useState } from "react";
import { Box, Card, CircularProgress, LinearProgress, Skeleton, Stack, Typography } from "@mui/material";

type Props = { mentors: number; mentees: number; startedAt: number };

// Shown while the backend is solving: an indeterminate bar, an elapsed timer and placeholder rows.
export default function MatchingProgress({ mentors, mentees, startedAt }: Props) {
    const [now, setNow] = useState(() => Date.now());

    useEffect(() => {
        const id = setInterval(() => setNow(Date.now()), 250);
        return () => clearInterval(id);
    }, []);

    const elapsed = Math.max(0, (now - startedAt) / 1000);
    const pairs = mentors * mentees;

    return (
        <Card sx={{ overflow: "hidden" }} role="status" aria-live="polite">
            <LinearProgress />
            <Box sx={{ p: 3 }}>
                <Stack direction="row" spacing={2} alignItems="center">
                    <CircularProgress size={28} thickness={4.5} />
                    <Box sx={{ flex: 1 }}>
                        <Typography variant="subtitle1" fontWeight={650}>Finding the best matches…</Typography>
                        <Typography variant="body2" color="text.secondary">
                            Comparing {mentors} mentors with {mentees} mentees ({pairs.toLocaleString()} possible pairs)
                        </Typography>
                    </Box>
                    <Typography variant="body2" color="text.secondary" sx={{ fontVariantNumeric: "tabular-nums" }}>
                        {elapsed.toFixed(elapsed < 10 ? 1 : 0)}s
                    </Typography>
                </Stack>

                {elapsed > 8 && (
                    <Typography variant="body2" color="text.secondary" sx={{ mt: 2 }}>
                        Still working. If the backend has been idle, it may be starting up, which can take up to a minute.
                    </Typography>
                )}

                <Stack spacing={1} sx={{ mt: 3 }} aria-hidden="true">
                    <Stack direction="row" spacing={1.5}>
                        {[0, 1, 2, 3].map(i => <Skeleton key={i} variant="rounded" height={64} sx={{ flex: 1 }} />)}
                    </Stack>
                    {[0, 1, 2, 3, 4].map(i => <Skeleton key={i} variant="rounded" height={36} sx={{ opacity: 1 - i * 0.16 }} />)}
                </Stack>
            </Box>
        </Card>
    );
}

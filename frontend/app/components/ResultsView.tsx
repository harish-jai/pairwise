"use client";
import { useMemo, useState } from "react";
import {
    Alert, Box, Button, Card, Chip, LinearProgress, Stack, Tab, Table, TableBody, TableCell,
    TableContainer, TableHead, TableRow, Tabs, TextField, Typography,
} from "@mui/material";
import { DownloadIcon } from "./icons";
import type { SolvedRun } from "./types";

const pct = (x: number) => `${Math.round(x * 100)}%`;

const csvCell = (v: unknown) => {
    const s = v === undefined || v === null ? "" : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
    return (
        <Box sx={{ flex: 1, minWidth: 150, p: 2, borderRadius: 2, border: 1, borderColor: "divider", bgcolor: "#FAFBFC" }}>
            <Typography variant="caption" color="text.secondary" fontWeight={600}>{label}</Typography>
            <Typography variant="h5" fontWeight={700} sx={{ mt: 0.25, fontVariantNumeric: "tabular-nums" }}>{value}</Typography>
            {sub && <Typography variant="caption" color="text.secondary">{sub}</Typography>}
        </Box>
    );
}

export default function ResultsView({ run }: { run: SolvedRun }) {
    const { results, extrasMetric, capacities, menteeMajors } = run;
    const assignments = results.assignments;
    const unassigned = results.unassigned ?? [];
    const total = assignments.length + unassigned.length;
    const [tab, setTab] = useState<"matches" | "load" | "unmatched">("matches");
    const [query, setQuery] = useState("");

    const sameMajor = assignments.filter(a => a.major_match).length;
    const avgExtras = assignments.length ? results.objective.extras_total / assignments.length : 0;
    const extrasLabel = extrasMetric === "count" ? "Avg shared activities" : "Avg activity similarity";
    const solver = results.metrics?.solver;

    const filtered = useMemo(() => {
        const q = query.trim().toLowerCase();
        if (!q) return assignments;
        return assignments.filter(a =>
            [a.mentee, a.mentee_name, a.mentor, a.mentor_name, menteeMajors[a.mentee]]
                .some(v => v?.toLowerCase().includes(q)));
    }, [assignments, query, menteeMajors]);

    const exportCsv = () => {
        const header = ["mentee_id", "mentee_name", "target_major", "mentor_id", "mentor_name", "major_match", "extras_score", "status"];
        const rows = [
            ...assignments.map(a => [a.mentee, a.mentee_name, menteeMajors[a.mentee], a.mentor, a.mentor_name, a.major_match, a.extras_score.toFixed(3), "matched"]),
            ...unassigned.map(u => [u.mentee, u.mentee_name, u.target_major, "", "", "", "", "unmatched"]),
        ];
        const csv = [header, ...rows].map(r => r.map(csvCell).join(",")).join("\n");
        const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
        const a = document.createElement("a");
        a.href = url;
        a.download = "pairwise-matches.csv";
        a.click();
        URL.revokeObjectURL(url);
    };

    return (
        <Card sx={{ p: { xs: 2, sm: 3 } }}>
            <Stack direction="row" justifyContent="space-between" alignItems="center" sx={{ mb: 2 }}>
                <Box>
                    <Typography variant="h6">Results</Typography>
                    <Typography variant="body2" color="text.secondary">
                        {unassigned.length ? `${assignments.length} of ${total} mentees matched` : `All ${total} mentees matched`}
                    </Typography>
                </Box>
                <Button variant="outlined" startIcon={<DownloadIcon size={18} />} onClick={exportCsv}>Download CSV</Button>
            </Stack>

            <Stack direction="row" spacing={1.5} useFlexGap flexWrap="wrap">
                <Stat label="Matched" value={`${assignments.length} / ${total}`} sub={pct(total ? assignments.length / total : 0)} />
                <Stat label="Same major" value={pct(assignments.length ? sameMajor / assignments.length : 0)} sub={`${sameMajor} of ${assignments.length} pairs`} />
                <Stat label={extrasLabel} value={avgExtras.toFixed(extrasMetric === "count" ? 1 : 2)} sub={`Metric: ${extrasMetric}`} />
                <Stat
                    label="Solver"
                    value={solver?.status ? solver.status.charAt(0) + solver.status.slice(1).toLowerCase() : "—"}
                    sub={solver?.wall_time_s !== undefined ? `${solver.wall_time_s.toFixed(2)}s · ${solver.mode ?? ""}` : undefined}
                />
            </Stack>

            {unassigned.length > 0 && (
                <Alert severity="warning" sx={{ mt: 2 }} action={
                    tab !== "unmatched" ? <Button color="inherit" size="small" onClick={() => setTab("unmatched")}>View</Button> : undefined
                }>
                    {unassigned.length} mentee{unassigned.length === 1 ? "" : "s"} could not be matched because every mentor is full
                    ({results.capacity?.total_capacity ?? assignments.length} places in total).
                </Alert>
            )}

            <Tabs value={tab} onChange={(_, v) => setTab(v)} sx={{ mt: 2, borderBottom: 1, borderColor: "divider" }}>
                <Tab value="matches" label={`Matches (${assignments.length})`} />
                <Tab value="load" label="Mentor load" />
                {unassigned.length > 0 && <Tab value="unmatched" label={`Unmatched (${unassigned.length})`} />}
            </Tabs>

            {tab === "matches" && (
                <>
                    <TextField
                        size="small" placeholder="Search by name, id or major" value={query}
                        onChange={e => setQuery(e.target.value)} sx={{ mt: 2, width: { xs: "100%", sm: 320 } }}
                    />
                    <TableContainer sx={{ mt: 1.5, maxHeight: 520, border: 1, borderColor: "divider", borderRadius: 2 }}>
                        <Table size="small" stickyHeader>
                            <TableHead>
                                <TableRow>
                                    <TableCell>Mentee</TableCell>
                                    <TableCell>Mentor</TableCell>
                                    <TableCell>Major</TableCell>
                                    <TableCell align="right">Activities</TableCell>
                                </TableRow>
                            </TableHead>
                            <TableBody>
                                {filtered.map((a, idx) => (
                                    <TableRow key={`${a.mentee}-${idx}`} hover>
                                        <TableCell>
                                            <Typography variant="body2" fontWeight={600}>{a.mentee_name || a.mentee}</Typography>
                                            <Typography variant="caption" color="text.secondary">{menteeMajors[a.mentee] || a.mentee}</Typography>
                                        </TableCell>
                                        <TableCell>{a.mentor_name || a.mentor}</TableCell>
                                        <TableCell>
                                            {a.major_match
                                                ? <Chip size="small" label="Same major" sx={{ bgcolor: "success.light", color: "success.main", fontWeight: 600 }} />
                                                : <Chip size="small" label="Different" variant="outlined" />}
                                        </TableCell>
                                        <TableCell align="right" sx={{ fontVariantNumeric: "tabular-nums" }}>
                                            {extrasMetric === "count" ? a.extras_score.toFixed(0) : a.extras_score.toFixed(2)}
                                        </TableCell>
                                    </TableRow>
                                ))}
                                {filtered.length === 0 && (
                                    <TableRow>
                                        <TableCell colSpan={4} align="center" sx={{ py: 4, color: "text.secondary" }}>
                                            No matches for “{query}”.
                                        </TableCell>
                                    </TableRow>
                                )}
                            </TableBody>
                        </Table>
                    </TableContainer>
                </>
            )}

            {tab === "load" && (
                <TableContainer sx={{ mt: 2, maxHeight: 520, border: 1, borderColor: "divider", borderRadius: 2 }}>
                    <Table size="small" stickyHeader>
                        <TableHead>
                            <TableRow>
                                <TableCell>Mentor</TableCell>
                                <TableCell sx={{ width: "45%" }}>Load</TableCell>
                                <TableCell align="right">Mentees / capacity</TableCell>
                            </TableRow>
                        </TableHead>
                        <TableBody>
                            {(results.load_by_mentor ?? []).map((m, idx) => {
                                const cap = capacities[m.mentor] ?? m.mentees;
                                const full = cap > 0 && m.mentees >= cap;
                                return (
                                    <TableRow key={`${m.mentor}-${idx}`} hover>
                                        <TableCell>{m.mentor_name || m.mentor}</TableCell>
                                        <TableCell>
                                            <LinearProgress
                                                variant="determinate"
                                                value={cap ? Math.min(100, (m.mentees / cap) * 100) : 0}
                                                color={full ? "primary" : "inherit"}
                                                sx={{ height: 8, borderRadius: 4, bgcolor: "#EEF0F3", color: full ? undefined : "#9AA3AF" }}
                                                aria-label={`${m.mentees} of ${cap}`}
                                            />
                                        </TableCell>
                                        <TableCell align="right" sx={{ fontVariantNumeric: "tabular-nums" }}>{m.mentees} / {cap}</TableCell>
                                    </TableRow>
                                );
                            })}
                        </TableBody>
                    </Table>
                </TableContainer>
            )}

            {tab === "unmatched" && (
                <>
                    <Typography variant="body2" color="text.secondary" sx={{ mt: 2 }}>
                        The solver kept the pairs with the best major and activity scores, so these mentees had the weakest options.
                        Raise mentor capacity to match them.
                    </Typography>
                    <TableContainer sx={{ mt: 1.5, maxHeight: 520, border: 1, borderColor: "divider", borderRadius: 2 }}>
                        <Table size="small" stickyHeader>
                            <TableHead>
                                <TableRow>
                                    <TableCell>Mentee</TableCell>
                                    <TableCell>Target major</TableCell>
                                    <TableCell>Reason</TableCell>
                                </TableRow>
                            </TableHead>
                            <TableBody>
                                {unassigned.map((u, idx) => (
                                    <TableRow key={`${u.mentee}-${idx}`} hover>
                                        <TableCell>
                                            <Typography variant="body2" fontWeight={600}>{u.mentee_name || u.mentee}</Typography>
                                            {u.mentee_name && <Typography variant="caption" color="text.secondary">{u.mentee}</Typography>}
                                        </TableCell>
                                        <TableCell>{u.target_major || "—"}</TableCell>
                                        <TableCell>{u.reason === "insufficient_capacity" ? "All mentors full" : u.reason}</TableCell>
                                    </TableRow>
                                ))}
                            </TableBody>
                        </Table>
                    </TableContainer>
                </>
            )}
        </Card>
    );
}

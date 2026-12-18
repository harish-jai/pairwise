"use client";
import { useRef, useState } from "react";
import Papa from "papaparse";
import axios from "axios";
import {
    Alert, AlertTitle, Box, Button, Card, CircularProgress, Collapse, FormControl, FormHelperText, InputLabel,
    Link, MenuItem, Select, Stack, TextField, Typography,
} from "@mui/material";
import UploadCard from "./UploadCard";
import MatchingProgress from "./MatchingProgress";
import ResultsView from "./ResultsView";
import { SparkIcon } from "./icons";
import type { ExtrasMetric, LoadedFile, Mentee, Mentor, PriorityMode, Results, SolvedRun } from "./types";

type CsvRow = Record<string, string | undefined>;
type ValidationIssue = { loc?: (string | number)[]; msg?: string };
type Side = "mentors" | "mentees";

const SAMPLE_MENTORS: Mentor[] = [
    { id: "m1", name: "Alice", major: "Computer Science", extracurriculars: ["ACM", "Robotics"], capacity: 2 },
    { id: "m2", name: "Ben", major: "Data Science", extracurriculars: ["Math Club", "Hack Club"], capacity: 1 },
    { id: "m3", name: "Chitra", major: "Computer Science", extracurriculars: ["Robotics", "Volunteering"], capacity: 2 },
];
const SAMPLE_MENTEES: Mentee[] = [
    { id: "s1", name: "Riya", target_major: "Computer Science", extracurriculars: ["Robotics", "Math Club"] },
    { id: "s2", name: "Evan", target_major: "Data Science", extracurriculars: ["ACM", "Hack Club"] },
    { id: "s3", name: "Maya", target_major: "Computer Science", extracurriculars: ["Volunteering"] },
    { id: "s4", name: "Leo", target_major: "Computer Science", extracurriculars: ["Robotics"] },
];

// Keep the loading view up at least this long, so a fast solve doesn't just flicker.
const MIN_LOADING_MS = 400;

const splitList = (s?: string) => (s || "").split(/[;,]/).map(x => x.trim()).filter(Boolean);
const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

// Turn a FastAPI validation location like ["body","mentors",3,"capacity"] into "Mentor row 4, capacity".
const describeLoc = (loc: (string | number)[] = []): string => {
    const [, list, index, field] = loc;
    if ((list === "mentors" || list === "mentees") && typeof index === "number") {
        const who = list === "mentors" ? "Mentor" : "Mentee";
        return `${who} row ${index + 1}${field ? `, ${field}` : ""}`;
    }
    return loc.filter(p => p !== "body").join(".");
};

// Build a readable message from whatever went wrong with the request.
const describeError = (err: unknown, backendUrl: string): { title: string; message: string } => {
    if (axios.isAxiosError(err)) {
        if (err.response) {
            const { status, data } = err.response;
            const detail = data?.detail;
            if (Array.isArray(detail)) {
                const lines = (detail as ValidationIssue[]).slice(0, 5).map(d => `${describeLoc(d.loc)}: ${d.msg}`);
                const more = detail.length > 5 ? ` (and ${detail.length - 5} more)` : "";
                return { title: "Some rows are not valid", message: lines.join("; ") + more };
            }
            if (typeof detail === "string") {
                return { title: `Matching failed (${data?.error ?? `HTTP ${status}`})`, message: detail };
            }
            return { title: `Matching failed (HTTP ${status})`, message: "The backend returned an unexpected response." };
        }
        if (err.code === "ECONNABORTED") {
            return { title: "Request timed out", message: "The backend took too long to respond. Try again, or try a smaller input." };
        }
        return {
            title: "Couldn't reach the backend",
            message: `No response from ${backendUrl}. Check that the backend is running, that the URL is correct, and that it allows requests from this site (CORS).`,
        };
    }
    return { title: "Something went wrong", message: err instanceof Error ? err.message : String(err) };
};

function SectionHeading({ step, title, subtitle }: { step: number; title: string; subtitle: string }) {
    return (
        <Stack direction="row" spacing={1.5} alignItems="flex-start" sx={{ mb: 1.5 }}>
            <Box sx={{
                width: 26, height: 26, borderRadius: "50%", flexShrink: 0, display: "grid", placeItems: "center",
                bgcolor: "primary.main", color: "primary.contrastText", fontSize: 13, fontWeight: 700, mt: 0.25,
            }}>{step}</Box>
            <Box>
                <Typography variant="h6">{title}</Typography>
                <Typography variant="body2" color="text.secondary">{subtitle}</Typography>
            </Box>
        </Stack>
    );
}

export default function ClientHome() {
    const [mentors, setMentors] = useState<Mentor[]>([]);
    const [mentees, setMentees] = useState<Mentee[]>([]);
    const [files, setFiles] = useState<Record<Side, LoadedFile | null>>({ mentors: null, mentees: null });
    const [fileErrors, setFileErrors] = useState<Record<Side, string | null>>({ mentors: null, mentees: null });
    const [priorityMode, setPriorityMode] = useState<PriorityMode>("weighted");
    const [bigM, setBigM] = useState<number>(1000);
    const [extrasMetric, setExtrasMetric] = useState<ExtrasMetric>("count");
    const [backendUrl, setBackendUrl] = useState<string>(process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000");
    const [showAdvanced, setShowAdvanced] = useState(false);
    const [run, setRun] = useState<SolvedRun | null>(null);
    const [loadingSince, setLoadingSince] = useState<number | null>(null);
    const [error, setError] = useState<{ title: string; message: string } | null>(null);
    const outputRef = useRef<HTMLDivElement>(null);

    const loading = loadingSince !== null;
    const totalCapacity = mentors.reduce((sum, m) => sum + m.capacity, 0);
    const shortfall = Math.max(0, mentees.length - totalCapacity);
    const ready = mentors.length > 0 && mentees.length > 0;

    const resetOutput = () => { setRun(null); setError(null); };

    const setSide = (side: Side, file: LoadedFile | null, fileError: string | null) => {
        setFiles(f => ({ ...f, [side]: file }));
        setFileErrors(e => ({ ...e, [side]: fileError }));
    };

    const parseCsv = (file: File, side: Side) => {
        resetOutput();
        const fail = (message: string) => {
            if (side === "mentors") setMentors([]); else setMentees([]);
            setSide(side, null, message);
        };
        if (!/\.csv$/i.test(file.name) && file.type !== "text/csv") {
            fail(`${file.name} isn't a CSV file. Export your sheet as .csv and try again.`);
            return;
        }
        Papa.parse<CsvRow>(file, {
            header: true,
            skipEmptyLines: true,
            transformHeader: h => h.trim().toLowerCase(),
            error: (err) => fail(`Couldn't read ${file.name}: ${err.message}`),
            complete: (res) => {
                const rows = res.data;
                const fields = res.meta.fields ?? [];
                if (!rows.length) {
                    fail(`${file.name} has no data rows. The first line should be a header row.`);
                    return;
                }
                const missing = side === "mentors"
                    ? [!fields.some(f => f === "id" || f === "mentor_id") && "id", !fields.includes("major") && "major"]
                    : [!fields.some(f => f === "id" || f === "mentee_id") && "id", !fields.some(f => f === "target_major" || f === "major") && "target_major"];
                const missingCols = missing.filter(Boolean);
                if (missingCols.length) {
                    fail(`${file.name} is missing the ${missingCols.join(" and ")} column${missingCols.length > 1 ? "s" : ""}. Found: ${fields.join(", ") || "none"}.`);
                    return;
                }
                const loaded: LoadedFile = { name: file.name, size: file.size, rows: rows.length };

                if (side === "mentors") {
                    // A blank capacity cell means the default of 1; anything else must be a whole number >= 0.
                    const badRows: string[] = [];
                    const parsed = rows.map((r, idx) => {
                        const raw = String(r.capacity ?? "").trim();
                        const capacity = raw === "" ? 1 : Number(raw);
                        if (!Number.isInteger(capacity) || capacity < 0) badRows.push(`row ${idx + 1} ("${raw}")`);
                        return { id: r.id || r.mentor_id || "", name: r.name, major: r.major || "", extracurriculars: splitList(r.extracurriculars), capacity };
                    });
                    if (badRows.length) {
                        fail(`Capacity must be a whole number of 0 or more (leave it blank for 1). Check ${badRows.slice(0, 5).join(", ")}${badRows.length > 5 ? ` and ${badRows.length - 5} more` : ""}.`);
                        return;
                    }
                    setMentors(parsed);
                } else {
                    setMentees(rows.map(r => ({
                        id: r.id || r.mentee_id || "", name: r.name, target_major: r.target_major || r.major || "", extracurriculars: splitList(r.extracurriculars),
                    })));
                }
                setSide(side, loaded, null);
            },
        });
    };

    const clearSide = (side: Side) => {
        resetOutput();
        if (side === "mentors") setMentors([]); else setMentees([]);
        setSide(side, null, null);
    };

    const loadSample = () => {
        resetOutput();
        setMentors(SAMPLE_MENTORS);
        setMentees(SAMPLE_MENTEES);
        setFiles({
            mentors: { name: "Sample mentors", rows: SAMPLE_MENTORS.length, isSample: true },
            mentees: { name: "Sample mentees", rows: SAMPLE_MENTEES.length, isSample: true },
        });
        setFileErrors({ mentors: null, mentees: null });
    };

    const runSolve = async () => {
        const payload = {
            mentors,
            mentees,
            scoring: { priority_mode: priorityMode, bigM, extras_metric: extrasMetric, major_rule: "exact" },
        };
        const started = Date.now();
        setLoadingSince(started);
        resetOutput();
        requestAnimationFrame(() => outputRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }));
        try {
            const { data } = await axios.post<Results>(`${backendUrl}/solve`, payload, { timeout: 60000 });
            await new Promise(r => setTimeout(r, Math.max(0, MIN_LOADING_MS - (Date.now() - started))));
            setRun({
                results: data,
                extrasMetric,
                capacities: Object.fromEntries(mentors.map(m => [m.id, m.capacity])),
                menteeMajors: Object.fromEntries(mentees.map(m => [m.id, m.target_major])),
            });
        } catch (err) {
            setError(describeError(err, backendUrl));
        } finally {
            setLoadingSince(null);
        }
    };

    const majorsCount = new Set(mentees.map(m => m.target_major.trim().toLowerCase()).filter(Boolean)).size;

    return (
        <Stack spacing={4}>
            {/* Step 1: data */}
            <Box component="section">
                <SectionHeading step={1} title="Upload your data" subtitle="One CSV for mentors and one for mentees. Headers aren't case-sensitive." />
                <Box sx={{ display: "grid", gridTemplateColumns: { xs: "1fr", md: "1fr 1fr" }, gap: 2 }}>
                    <UploadCard
                        title="Mentors"
                        columns="id, name, major, extracurriculars, capacity"
                        templateHref="/samples/mentors.csv"
                        file={files.mentors}
                        summary={mentors.length ? `${plural(mentors.length, "mentor")} · ${plural(totalCapacity, "place")} in total` : undefined}
                        error={fileErrors.mentors}
                        disabled={loading}
                        onFile={f => parseCsv(f, "mentors")}
                        onClear={() => clearSide("mentors")}
                    />
                    <UploadCard
                        title="Mentees"
                        columns="id, name, target_major, extracurriculars"
                        templateHref="/samples/mentees.csv"
                        file={files.mentees}
                        summary={mentees.length ? `${plural(mentees.length, "mentee")} · ${plural(majorsCount, "target major")}` : undefined}
                        error={fileErrors.mentees}
                        disabled={loading}
                        onFile={f => parseCsv(f, "mentees")}
                        onClear={() => clearSide("mentees")}
                    />
                </Box>
                <Typography variant="body2" color="text.secondary" sx={{ mt: 1.5 }}>
                    Just trying it out?{" "}
                    <Link component="button" type="button" onClick={loadSample} disabled={loading} underline="hover" sx={{ fontWeight: 600, verticalAlign: "baseline" }}>
                        Load sample data
                    </Link>
                </Typography>
            </Box>

            {/* Step 2: settings */}
            <Box component="section">
                <SectionHeading step={2} title="Choose how to match" subtitle="Each mentee gets at most one mentor, and no mentor goes over their capacity." />
                <Card sx={{ p: 2.5 }}>
                    <Box sx={{ display: "grid", gridTemplateColumns: { xs: "1fr", sm: "1fr 1fr 1fr" }, gap: 2 }}>
                        <FormControl size="small" fullWidth>
                            <InputLabel id="mode-label">Priority</InputLabel>
                            <Select labelId="mode-label" value={priorityMode} label="Priority" onChange={e => setPriorityMode(e.target.value as PriorityMode)} disabled={loading}>
                                <MenuItem value="weighted">Weighted</MenuItem>
                                <MenuItem value="lexicographic">Major first, strictly</MenuItem>
                            </Select>
                            <FormHelperText>
                                {priorityMode === "weighted"
                                    ? "Scores each pair: a major match is worth the weight below, plus the activity overlap score."
                                    : "Maximizes major matches first, then shared activities among those."}
                            </FormHelperText>
                        </FormControl>
                        <TextField
                            size="small" type="number" label="Major match weight" value={bigM} fullWidth
                            onChange={e => setBigM(parseInt(e.target.value || "1000"))}
                            disabled={loading || priorityMode !== "weighted"}
                            helperText={priorityMode === "weighted" ? "How many activity points one major match is worth. The default 1000 means major always comes first." : "Only used with Weighted priority."}
                        />
                        <FormControl size="small" fullWidth>
                            <InputLabel id="extras-label">Activity overlap</InputLabel>
                            <Select labelId="extras-label" value={extrasMetric} label="Activity overlap" onChange={e => setExtrasMetric(e.target.value as ExtrasMetric)} disabled={loading}>
                                <MenuItem value="count">Count shared</MenuItem>
                                <MenuItem value="jaccard">Jaccard similarity</MenuItem>
                                <MenuItem value="cosine">Cosine similarity</MenuItem>
                            </Select>
                            <FormHelperText>
                                {extrasMetric === "count" ? "Number of extracurriculars both share." : "Share of activities in common (0 to 1), fairer when list lengths vary."}
                            </FormHelperText>
                        </FormControl>
                    </Box>
                    <Link component="button" type="button" variant="body2" underline="hover" onClick={() => setShowAdvanced(s => !s)} sx={{ mt: 2 }}>
                        {showAdvanced ? "Hide advanced" : "Advanced"}
                    </Link>
                    <Collapse in={showAdvanced}>
                        <TextField
                            size="small" label="Backend URL" value={backendUrl} onChange={e => setBackendUrl(e.target.value)}
                            disabled={loading} sx={{ mt: 2, width: { xs: "100%", sm: 420 } }}
                            helperText="Where the matching service runs."
                        />
                    </Collapse>
                </Card>
            </Box>

            {/* Run bar */}
            <Card sx={{ p: 2.5, bgcolor: ready ? "#FFFFFF" : "#FAFBFC" }}>
                <Stack direction={{ xs: "column", sm: "row" }} spacing={2} alignItems={{ xs: "stretch", sm: "center" }}>
                    <Box sx={{ flex: 1 }}>
                        {ready ? (
                            <>
                                <Typography variant="subtitle1" fontWeight={650}>
                                    {plural(mentors.length, "mentor")} · {plural(totalCapacity, "place")} · {plural(mentees.length, "mentee")}
                                </Typography>
                                <Typography variant="body2" color={shortfall ? "warning.main" : "text.secondary"}>
                                    {shortfall
                                        ? `${plural(shortfall, "mentee")} will be left unmatched: every mentor will be filled to capacity. Raise capacities to match everyone.`
                                        : "There's room for every mentee."}
                                </Typography>
                            </>
                        ) : (
                            <Typography variant="body2" color="text.secondary">
                                {!mentors.length && !mentees.length ? "Upload both CSVs, or load the sample data, to get started."
                                    : !mentors.length ? "Upload the mentors CSV to continue." : "Upload the mentees CSV to continue."}
                            </Typography>
                        )}
                    </Box>
                    <Button
                        variant="contained" size="large" onClick={runSolve} disabled={loading || !ready}
                        startIcon={loading ? <CircularProgress size={18} color="inherit" /> : <SparkIcon size={18} />}
                        sx={{ px: 3, minWidth: 180 }}
                    >
                        {loading ? "Matching…" : run ? "Run again" : "Run matching"}
                    </Button>
                </Stack>
            </Card>

            {/* Output */}
            <Box ref={outputRef} sx={{ scrollMarginTop: 16 }}>
                {loadingSince !== null && <MatchingProgress mentors={mentors.length} mentees={mentees.length} startedAt={loadingSince} />}
                {!loading && error && (
                    <Alert severity="error" onClose={() => setError(null)} variant="outlined" sx={{ bgcolor: "error.light" }}>
                        <AlertTitle>{error.title}</AlertTitle>
                        {error.message}
                    </Alert>
                )}
                {!loading && run && <ResultsView run={run} />}
            </Box>
        </Stack>
    );
}

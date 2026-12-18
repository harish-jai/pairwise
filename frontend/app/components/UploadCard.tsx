"use client";
import { useRef, useState } from "react";
import { Alert, Box, Button, Card, IconButton, Link, Stack, Tooltip, Typography } from "@mui/material";
import { alpha } from "@mui/material/styles";
import { CloseIcon, FileIcon, UploadIcon } from "./icons";
import type { LoadedFile } from "./types";

type Props = {
    title: string;
    columns: string;
    templateHref: string;
    file: LoadedFile | null;
    summary?: string;
    error?: string | null;
    disabled?: boolean;
    onFile: (file: File) => void;
    onClear: () => void;
};

const formatSize = (bytes?: number) => {
    if (bytes === undefined) return null;
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
};

export default function UploadCard({ title, columns, templateHref, file, summary, error, disabled, onFile, onClear }: Props) {
    const inputRef = useRef<HTMLInputElement>(null);
    const [dragging, setDragging] = useState(false);

    const pick = () => !disabled && inputRef.current?.click();

    const hiddenInput = (
        <input
            ref={inputRef}
            hidden
            type="file"
            accept=".csv,text/csv"
            onChange={(e) => {
                if (e.target.files?.[0]) onFile(e.target.files[0]);
                e.target.value = ""; // let the same file be chosen again
            }}
        />
    );

    return (
        <Card sx={{ p: 2.5, display: "flex", flexDirection: "column", gap: 1.5 }}>
            <Stack direction="row" justifyContent="space-between" alignItems="baseline">
                <Typography variant="subtitle1" fontWeight={650}>{title}</Typography>
                <Link href={templateHref} download variant="body2" underline="hover">Download template</Link>
            </Stack>

            {file ? (
                <Box
                    sx={{
                        display: "flex", alignItems: "center", gap: 1.5, p: 1.5, borderRadius: 2,
                        border: 1, borderColor: "divider", bgcolor: "#FAFBFC",
                    }}
                >
                    <Box sx={{
                        width: 40, height: 40, borderRadius: 1.5, flexShrink: 0, display: "grid", placeItems: "center",
                        bgcolor: "primary.light", color: "primary.dark",
                    }}>
                        <FileIcon />
                    </Box>
                    <Box sx={{ minWidth: 0, flex: 1 }}>
                        <Typography variant="body2" fontWeight={600} noWrap title={file.name}>{file.name}</Typography>
                        <Typography variant="caption" color="text.secondary" component="div">
                            {[file.isSample ? "Built-in example" : formatSize(file.size), `${file.rows} row${file.rows === 1 ? "" : "s"}`]
                                .filter(Boolean).join(" · ")}
                        </Typography>
                    </Box>
                    <Button size="small" onClick={pick} disabled={disabled}>Replace</Button>
                    <Tooltip title={`Remove ${title.toLowerCase()}`}>
                        <span>
                            <IconButton size="small" onClick={onClear} disabled={disabled} aria-label={`Remove ${title.toLowerCase()}`}>
                                <CloseIcon size={18} />
                            </IconButton>
                        </span>
                    </Tooltip>
                    {hiddenInput}
                </Box>
            ) : (
                <Box
                    role="button"
                    tabIndex={disabled ? -1 : 0}
                    aria-label={`Upload ${title.toLowerCase()} CSV`}
                    onClick={pick}
                    onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } }}
                    onDragOver={(e) => { e.preventDefault(); if (!disabled) setDragging(true); }}
                    onDragLeave={() => setDragging(false)}
                    onDrop={(e) => {
                        e.preventDefault();
                        setDragging(false);
                        const dropped = e.dataTransfer.files?.[0];
                        if (dropped && !disabled) onFile(dropped);
                    }}
                    sx={(t) => ({
                        display: "flex", flexDirection: "column", alignItems: "center", textAlign: "center", gap: 0.75,
                        px: 2, py: 3.5, borderRadius: 2, cursor: disabled ? "default" : "pointer",
                        border: "1.5px dashed",
                        borderColor: dragging ? "primary.main" : error ? "error.main" : "divider",
                        bgcolor: dragging ? alpha(t.palette.primary.main, 0.06) : "transparent",
                        transition: "border-color 120ms, background-color 120ms",
                        "&:hover": disabled ? {} : { borderColor: "primary.main", bgcolor: alpha(t.palette.primary.main, 0.03) },
                        "&:focus-visible": { outline: `2px solid ${t.palette.primary.main}`, outlineOffset: 2 },
                    })}
                >
                    <Box sx={{ color: dragging ? "primary.main" : "text.secondary" }}><UploadIcon size={24} /></Box>
                    <Typography variant="body2">
                        <b>{dragging ? "Drop to upload" : "Drag a CSV here"}</b>
                        {!dragging && <> or <Box component="span" sx={{ color: "primary.main", fontWeight: 600 }}>browse</Box></>}
                    </Typography>
                    <Typography variant="caption" color="text.secondary">Columns: {columns}</Typography>
                    {hiddenInput}
                </Box>
            )}

            {file && summary && !error && (
                <Typography variant="body2" color="text.secondary">{summary}</Typography>
            )}
            {error && <Alert severity="error" sx={{ py: 0 }}>{error}</Alert>}
        </Card>
    );
}

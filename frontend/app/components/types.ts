export type Mentor = { id: string; name?: string; major: string; extracurriculars: string[]; capacity: number };
export type Mentee = { id: string; name?: string; target_major: string; extracurriculars: string[] };

export type PriorityMode = "lexicographic" | "weighted";
export type ExtrasMetric = "count" | "jaccard" | "cosine";

export type Assignment = {
    mentee: string;
    mentee_name?: string;
    mentor: string;
    mentor_name?: string;
    major_match: boolean;
    extras_score: number;
};

export type Unassigned = {
    mentee: string;
    mentee_name?: string;
    target_major: string;
    reason: string;
};

export type Results = {
    objective: { major_matches: number; extras_total: number };
    assignments: Assignment[];
    unassigned?: Unassigned[];
    capacity?: { total_capacity: number; mentees: number; shortfall: number };
    load_by_mentor?: { mentor: string; mentor_name?: string; mentees: number }[];
    metrics?: {
        quality?: { same_major_rate?: number; avg_extras?: number; matched_rate?: number };
        solver?: { status?: string; wall_time_s?: number; mode?: string };
    };
};

// Details about a loaded data source, shown on its upload card.
export type LoadedFile = { name: string; size?: number; rows: number; isSample?: boolean };

// A finished run, with the inputs needed to explain it.
export type SolvedRun = {
    results: Results;
    extrasMetric: ExtrasMetric;
    capacities: Record<string, number>;
    menteeMajors: Record<string, string>;
};

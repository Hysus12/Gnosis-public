from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table


@dataclass(slots=True)
class OperatorUX:
    console: Console
    verbose: bool = False
    output_format: str = "text"

    @property
    def enabled(self) -> bool:
        return self.output_format == "text"

    def banner(self) -> None:
        if not self.enabled:
            return
        indent = "  "
        header_lines = [
            "┌──────────────────────────────────────────────────────────────────────┐",
            "│ PRIORA Operator CLI                                                 │",
            "│ Survey Prior Simulation & Comparison System                         │",
            "└──────────────────────────────────────────────────────────────────────┘",
            "",
        ]
        banner_lines = [
            "██████╗   ██████╗   ██╗   ██████╗   ██████╗    █████╗",
            "██╔══██╗  ██╔══██╗  ██║  ██╔═══██╗  ██╔══██╗  ██╔══██╗",
            "██████╔╝  ██████╔╝  ██║  ██║   ██║  ██████╔╝  ███████║",
            "██╔═══╝   ██╔══██╗  ██║  ██║   ██║  ██╔══██╗  ██╔══██║",
            "██║       ██║  ██║  ██║  ╚██████╔╝  ██║  ██║  ██║  ██║",
            "╚═╝       ╚═╝  ╚═╝  ╚═╝   ╚═════╝   ╚═╝  ╚═╝  ╚═╝  ╚═╝",
        ]
        for line in header_lines:
            self.console.print(f"{indent}{line}", style="bold cyan")
        for line in banner_lines:
            self.console.print(f"{indent}{line}", style="bold #8fb3ff")
        self.console.print()

    def intro(self, *, repo_path: Path, show_help_hint: bool = True) -> None:
        if not self.enabled:
            return
        indent = "  "
        self.console.print(f"{indent}[info ] runtime=windows-cmd", style="white", markup=False)
        self.console.print(f"{indent}[info ] mode=operator", style="white", markup=False)
        self.console.print(f"{indent}[info ] repo={repo_path}", style="white", markup=False)
        self.console.print(f"{indent}[stage] bootstrap cli ........ done", style="cyan", markup=False)
        self.console.print(f"{indent}[stage] resolve environment .. done", style="cyan", markup=False)
        self.console.print(f"{indent}[stage] load registry ........ done", style="cyan", markup=False)
        self.console.print()
        if show_help_hint:
            self.console.print(f"{indent}Type `priora --help` to see available commands.", style="dim")
            self.console.print()

    def log(self, tag: str, message: str, *, style: str = "white") -> None:
        if not self.enabled:
            return
        self.console.print(f"[bold {style}][{tag}][/bold {style}] {message}")

    def info(self, message: str) -> None:
        self.log("INFO", message, style="white")

    def warn(self, message: str) -> None:
        self.log("WARN", message, style="yellow")

    def error(self, message: str) -> None:
        self.log("ERROR", message, style="red")

    def metric(self, message: str) -> None:
        self.log("METRIC", message, style="magenta")

    def export(self, message: str) -> None:
        self.log("EXPORT", message, style="green")

    def cache(self, message: str) -> None:
        self.log("CACHE", message, style="blue")

    def verbose_log(self, message: str) -> None:
        if self.verbose:
            self.log("DETAIL", message, style="dim")

    @contextmanager
    def stage(self, title: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        self.console.rule(f"[bold cyan]{title}[/bold cyan]")
        start = time.perf_counter()
        self.log("STAGE", f"{title} started", style="cyan")
        try:
            yield
        except Exception:
            duration = time.perf_counter() - start
            self.log("ERROR", f"{title} failed after {duration:.2f}s", style="red")
            raise
        duration = time.perf_counter() - start
        self.log("STAGE", f"{title} completed in {duration:.2f}s", style="cyan")

    def progress(self, description: str) -> Progress:
        return Progress(
            SpinnerColumn(style="cyan"),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=None),
            MofNCompleteColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=self.console,
            transient=False,
            disable=not self.enabled,
        )

    def summary_panel(self, title: str, rows: list[tuple[str, str]]) -> None:
        if not self.enabled:
            return
        table = Table.grid(padding=(0, 1))
        table.add_column(style="cyan", no_wrap=True)
        table.add_column(style="white")
        for key, value in rows:
            table.add_row(key, value)
        self.console.print(Panel(table, title=title, border_style="cyan"))

    def table(self, title: str, columns: list[str], rows: list[list[str]]) -> None:
        if not self.enabled:
            return
        table = Table(title=title, header_style="bold cyan")
        for column in columns:
            table.add_column(column)
        for row in rows:
            table.add_row(*row)
        self.console.print(table)

    def path_rows(self, paths: list[Path]) -> list[tuple[str, str]]:
        return [(f"artifact_{index + 1}", str(path)) for index, path in enumerate(paths)]

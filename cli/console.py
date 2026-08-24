"""Rich-based terminal presentation layer.

All user-facing output funnels through here so the agent, tools and REPL never
print directly and formatting stays consistent.
"""

from __future__ import annotations

import json

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

console = Console()

BANNER = r"""
       _ _    ____ _           _
  __ _(_) |_ / ___| |__   __ _| |_
 / _` | | __| |   | '_ \ / _` | __|
| (_| | | |_| |___| | | | (_| | |_
 \__, |_|\__|\____|_| |_|\__,_|\__|
 |___/
"""


def printBanner(model: str, project: str, backend: str) -> None:
    console.print(Text(BANNER, style="bold cyan"))
    console.print(
        Panel(
            f"[bold]Project:[/bold] {project}\n"
            f"[bold]Model:[/bold]   {model}\n"
            f"[bold]GitHub:[/bold]  {backend}",
            title="gitChat",
            subtitle="type /help for commands",
            border_style="cyan",
        )
    )


def printInfo(message: str) -> None:
    console.print(f"[cyan]i[/cyan] {message}")


def printSuccess(message: str) -> None:
    console.print(f"[green]OK[/green] {message}")


def printWarning(message: str) -> None:
    console.print(f"[yellow]![/yellow] {message}")


def printError(message: str) -> None:
    console.print(f"[bold red]x[/bold red] {message}")


def _formatArgs(args: dict) -> str:
    if not args:
        return ""
    parts = []
    for key, value in args.items():
        rendered = json.dumps(value) if not isinstance(value, str) else value
        if len(rendered) > 60:
            rendered = rendered[:57] + "..."
        parts.append(f"{key}={rendered}")
    return ", ".join(parts)


def printToolStart(name: str, args: dict) -> None:
    console.print(f"  [dim]->[/dim] [bold blue]{name}[/bold blue][dim]({_formatArgs(args)})[/dim]")


def printToolEnd(name: str, ok: bool, preview: str) -> None:
    if ok:
        return
    firstLine = (preview or "").strip().splitlines()[0] if preview else "failed"
    console.print(f"     [yellow]{firstLine}[/yellow]")


def printAnswer(answer: str, footer: str = "") -> None:
    console.print()
    console.print(Panel(Markdown(answer), border_style="green", title="gitChat", title_align="left"))
    if footer:
        console.print(f"[dim]{footer}[/dim]")
    console.print()


def confirmDestructive(summary: str, command: str) -> bool:
    """Blocking y/N gate for irreversible operations. Defaults to No."""
    console.print()
    console.print(
        Panel(
            f"[bold yellow]{summary}[/bold yellow]\n\n[white on grey23] {command} [/white on grey23]",
            title="[bold red]Confirm destructive operation[/bold red]",
            border_style="red",
        )
    )
    try:
        answer = Prompt.ask("  Proceed?", choices=["y", "n"], default="n", console=console)
    except (KeyboardInterrupt, EOFError):
        console.print("[dim]  cancelled[/dim]")
        return False
    approved = answer.lower() == "y"
    console.print("[green]  approved[/green]" if approved else "[yellow]  declined[/yellow]")
    return approved


def askQuery(prompt: str = "gitChat") -> str:
    return Prompt.ask(f"\n[bold cyan]{prompt}[/bold cyan]", console=console)


def printTable(title: str, columns: list[str], rows: list[list[str]]) -> None:
    table = Table(title=title, border_style="cyan", title_justify="left")
    for column in columns:
        table.add_column(column, overflow="fold")
    for row in rows:
        table.add_row(*row)
    console.print(table)


HELP_TEXT = """
[bold]Commands[/bold]
  [cyan]/help[/cyan]              Show this help
  [cyan]/status[/cyan]            Session, memory and project summary
  [cyan]/sessions[/cyan]          List previous sessions for this project
  [cyan]/resume <id>[/cyan]       Continue a previous session
  [cyan]/new[/cyan]               Start a fresh session
  [cyan]/model <provider>[/cyan]  Switch LLM: openai or anthropic
  [cyan]/clear[/cyan]             Clear the screen
  [cyan]/exit[/cyan]              Quit

[bold]Examples[/bold]
  what changed since yesterday?
  stage the src folder and commit it with a sensible message
  create a branch called feature/login and switch to it
  open a PR from this branch to main describing the changes
  which CI runs failed recently?
"""


def printHelp() -> None:
    console.print(Panel(HELP_TEXT.strip(), border_style="cyan", title="help"))

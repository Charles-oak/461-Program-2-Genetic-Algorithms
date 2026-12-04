
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main as ga  # noqa: E402


class ScheduleApp(tk.Tk):
    """Run the GA and display its fitness history and final schedule."""

    def __init__(self):
        super().__init__()
        self.title('CS 461 | Genetic Algorithm Scheduler')
        self.geometry('1250x790')
        self.minsize(1010, 675)
        self.configure(bg='#f3f6fa')
        self.events = queue.Queue()
        self.history = []
        self.result = None
        self.running = False
        self.population = tk.StringVar(value='250')
        self.seed = tk.StringVar(value='461')
        self.output_path = tk.StringVar(value=str(PROJECT_ROOT / 'output'))
        self.status = tk.StringVar(value='Ready — press Run Genetic Algorithm')
        self.best = tk.StringVar(value='—')
        self.average = tk.StringVar(value='—')
        self.generation = tk.StringVar(value='—')
        self.mutation = tk.StringVar(value='0.01000000')
        self._init_styles()
        self._create_layout()
        self.after(80, self._process_events)

    def _init_styles(self):
        style = ttk.Style(self)
        if 'clam' in style.theme_names():
            style.theme_use('clam')
        style.configure('Main.TFrame', background='#f3f6fa')
        style.configure('Panel.TFrame', background='#ffffff')
        style.configure('Panel.TLabel', background='#ffffff', foreground='#1f2937', font=('Segoe UI', 10))
        style.configure('Title.TLabel', background='#f3f6fa', foreground='#17253c', font=('Segoe UI', 19, 'bold'))
        style.configure('Subtitle.TLabel', background='#f3f6fa', foreground='#64748b', font=('Segoe UI', 10))
        style.configure('PanelHeading.TLabel', background='#ffffff', foreground='#17253c', font=('Segoe UI', 12, 'bold'))
        style.configure('Value.TLabel', background='#ffffff', foreground='#17253c', font=('Segoe UI', 17, 'bold'))
        style.configure('Primary.TButton', padding=(16, 11), font=('Segoe UI', 10, 'bold'))
        style.configure('TEntry', padding=5)
        style.configure('Treeview', rowheight=26, font=('Segoe UI', 9))
        style.configure('Treeview.Heading', font=('Segoe UI', 9, 'bold'))

    def _create_layout(self):
        root = ttk.Frame(self, style='Main.TFrame', padding=18)
        root.pack(fill='both', expand=True)
        ttk.Label(root, text='Genetic Algorithm Scheduler', style='Title.TLabel').pack(anchor='w')
        ttk.Label(root, text='CS 461 Program 2  •  Softmax selection  •  Single-point crossover  •  Adaptive mutation  •  No elitism', style='Subtitle.TLabel').pack(anchor='w', pady=(2, 12))

        layout = ttk.Panedwindow(root, orient='horizontal')
        layout.pack(fill='both', expand=True)
        left = ttk.Frame(layout, style='Main.TFrame')
        right = ttk.Frame(layout, style='Main.TFrame')
        layout.add(left, weight=3)
        layout.add(right, weight=4)

        control = ttk.LabelFrame(left, text=' Run settings ', padding=12)
        control.pack(fill='x', padx=(0, 10), pady=(0, 10))
        control.columnconfigure(1, weight=1)
        ttk.Label(control, text='Population (≥ 250)').grid(row=0, column=0, sticky='w', pady=4)
        ttk.Entry(control, textvariable=self.population, width=14).grid(row=0, column=1, sticky='ew', padx=(12, 0), pady=4)
        ttk.Label(control, text='Random seed').grid(row=1, column=0, sticky='w', pady=4)
        ttk.Entry(control, textvariable=self.seed, width=14).grid(row=1, column=1, sticky='ew', padx=(12, 0), pady=4)
        ttk.Label(control, text='Output folder').grid(row=2, column=0, sticky='w', pady=4)
        folder_row = ttk.Frame(control)
        folder_row.grid(row=2, column=1, sticky='ew', padx=(12, 0), pady=4)
        folder_row.columnconfigure(0, weight=1)
        ttk.Entry(folder_row, textvariable=self.output_path).grid(row=0, column=0, sticky='ew')
        ttk.Button(folder_row, text='Browse', command=self._browse).grid(row=0, column=1, padx=(5, 0))
        self.run_button = ttk.Button(control, text='▶  Run Genetic Algorithm', command=self._start, style='Primary.TButton')
        self.run_button.grid(row=3, column=0, columnspan=2, sticky='ew', pady=(12, 6))
        ttk.Button(control, text='Open output folder', command=self._open_folder).grid(row=4, column=0, columnspan=2, sticky='ew')
        ttk.Label(control, text='Initial mutation rate: 0.01  •  Minimum: 100 generations  •  Stop when adjacent average improvement < 1%', wraplength=405, foreground='#64748b').grid(row=5, column=0, columnspan=2, sticky='w', pady=(10, 0))

        stats = ttk.LabelFrame(left, text=' Run results ', padding=12)
        stats.pack(fill='x', padx=(0, 10), pady=(0, 10))
        for col in (0, 1):
            stats.columnconfigure(col, weight=1)
        for row, items in enumerate(((('Generation', self.generation), ('Best fitness', self.best)), (('Average fitness', self.average), ('Mutation rate (next)', self.mutation)))):
            for col, (label, value) in enumerate(items):
                card = ttk.Frame(stats, style='Panel.TFrame', padding=6)
                card.grid(row=row, column=col, sticky='ew', padx=4, pady=5)
                ttk.Label(card, text=label, style='Panel.TLabel').pack(anchor='w')
                ttk.Label(card, textvariable=value, style='Value.TLabel').pack(anchor='w', pady=(2, 0))

        schedule_frame = ttk.LabelFrame(left, text=' Final-generation best schedule ', padding=8)
        schedule_frame.pack(fill='both', expand=True, padx=(0, 10))
        columns = ('activity', 'room', 'time', 'facilitator')
        self.table = ttk.Treeview(schedule_frame, columns=columns, show='headings', height=11)
        for key, heading, width in [('activity', 'Activity', 86), ('room', 'Room', 110), ('time', 'Time', 74), ('facilitator', 'Facilitator', 100)]:
            self.table.heading(key, text=heading)
            self.table.column(key, width=width, minwidth=65, anchor='center')
        scroll = ttk.Scrollbar(schedule_frame, orient='vertical', command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side='left', fill='both', expand=True)
        scroll.pack(side='right', fill='y')

        chart_frame = ttk.LabelFrame(right, text=' Fitness over generations — Best / Average / Worst ', padding=8)
        chart_frame.pack(fill='both', expand=True, pady=(0, 10))
        self.fitness_canvas = tk.Canvas(chart_frame, bg='#ffffff', highlightthickness=0, height=270)
        self.fitness_canvas.pack(fill='both', expand=True)
        self.fitness_canvas.bind('<Configure>', lambda _e: self._plot_fitness())

        mutation_frame = ttk.LabelFrame(right, text=' Adaptive mutation rate ', padding=8)
        mutation_frame.pack(fill='both', expand=True, pady=(0, 10))
        self.mutation_canvas = tk.Canvas(mutation_frame, bg='#ffffff', highlightthickness=0, height=170)
        self.mutation_canvas.pack(fill='both', expand=True)
        self.mutation_canvas.bind('<Configure>', lambda _e: self._plot_mutation())

        progress = ttk.LabelFrame(right, text=' Run status ', padding=10)
        progress.pack(fill='x')
        ttk.Label(progress, textvariable=self.status, wraplength=650).pack(anchor='w')
        self.bar = ttk.Progressbar(progress, mode='indeterminate')
        self.bar.pack(fill='x', pady=(8, 0))

    def _browse(self):
        selected = filedialog.askdirectory(initialdir=str(PROJECT_ROOT))
        if selected:
            self.output_path.set(selected)

    def _open_folder(self):
        folder = Path(self.output_path.get()).expanduser().resolve()
        if not folder.exists():
            messagebox.showinfo('Output folder', 'The folder does not exist yet. Run the algorithm first.')
            return
        try:
            if sys.platform.startswith('win'):
                os.startfile(str(folder))
            elif sys.platform == 'darwin':
                subprocess.Popen(['open', str(folder)])
            else:
                subprocess.Popen(['xdg-open', str(folder)])
        except Exception as error:
            messagebox.showerror('Open folder', str(error))

    def _start(self):
        if self.running:
            return
        try:
            population = int(self.population.get())
            seed = int(self.seed.get())
            if population < 250:
                raise ValueError('Population must be at least 250.')
            output = Path(self.output_path.get()).expanduser().resolve()
        except (ValueError, OSError) as error:
            messagebox.showerror('Invalid settings', str(error))
            return
        self.running = True
        self.run_button.state(['disabled'])
        self.status.set('Running the genetic algorithm... Results and charts will appear when it finishes.')
        self.history = []
        self.result = None
        self.bar.start(12)
        for item in self.table.get_children():
            self.table.delete(item)
        self._plot_fitness()
        self._plot_mutation()

        def worker():
            try:
                # The supplied main.py does not accept progress_callback.
                # Run the original GA unchanged, then display its complete history.
                result = ga.run_ga(
                    pop_size=population,
                    seed=seed,
                    min_gens=100,
                    quiet=True
                )
                ga.write_results(result, output, population)
                self.events.put(('done', result))
            except Exception as error:
                self.events.put(('error', str(error)))

        threading.Thread(target=worker, daemon=True).start()

    def _process_events(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == 'progress':
                    self.history.append(payload)
                    generation = payload['generation']
                    self.generation.set(str(generation))
                    self.best.set(f"{payload['best']:.3f}")
                    self.average.set(f"{payload['average']:.3f}")
                    self.mutation.set(f"{payload['mutation_rate_next']:.8f}")
                    self.status.set(f"Evaluating generation {generation}; minimum required generations: 100")
                    # Progress is indeterminate because the stopping generation is unknown.
                    # Redraw every fifth generation rather than on every single point.
                    if generation == 1 or generation % 5 == 0:
                        self._plot_fitness()
                        self._plot_mutation()
                elif kind == 'done':
                    self.result = payload
                    self.running = False
                    self.run_button.state(['!disabled'])
                    self.bar.stop()
                    self.history = payload['history']
                    self.generation.set(str(len(self.history)))
                    self.best.set(f"{payload['final_best']:.3f}")
                    self.average.set(f"{self.history[-1]['average']:.3f}")
                    self.mutation.set(f"{self.history[-1]['mutation_rate_next']:.8f}")
                    self._populate_schedule(payload['schedule'])
                    self._plot_fitness()
                    self._plot_mutation()
                    summary = ga.violations(payload['schedule'])
                    issue_count = sum(summary.values())
                    self.status.set(f"Complete: {len(payload['history'])} generations; final best = {payload['final_best']:.3f}; diagnostic count = {issue_count}. Four output files saved.")
                elif kind == 'error':
                    self.running = False
                    self.bar.stop()
                    self.run_button.state(['!disabled'])
                    self.status.set('Run failed — see error message')
                    messagebox.showerror('Run failed', payload)
        except queue.Empty:
            pass
        self.after(80, self._process_events)

    def _populate_schedule(self, schedule):
        indices = sorted(range(len(ga.NAMES)), key=lambda i: (int(schedule[i, 1]), ga.NAMES[i]))
        for i in indices:
            room, time, facilitator = map(int, schedule[i])
            self.table.insert('', 'end', values=(ga.NAMES[i], ga.ROOM_NAMES[room], ga.TIMES[time], ga.FACILITATORS[facilitator]))

    def _plot_axes(self, canvas, xvals, all_yvals, y_format):
        canvas.delete('all')
        width, height = max(canvas.winfo_width(), 340), max(canvas.winfo_height(), 130)
        l, r, t, b = 56, width - 17, 15, height - 37
        if not xvals or not all_yvals:
            canvas.create_text(width / 2, height / 2, text='Run the algorithm to display the chart', fill='#94a3b8', font=('Segoe UI', 11))
            return None
        y_min = min(min(v) for v in all_yvals if v)
        y_max = max(max(v) for v in all_yvals if v)
        y_pad = (y_max - y_min) * .09 or max(abs(y_max) * .1, .01)
        y_min, y_max = y_min - y_pad, y_max + y_pad
        x_min, x_max = min(xvals), max(xvals)
        if x_min == x_max:
            x_max += 1
        x_pos = lambda x: l + (x - x_min) / (x_max - x_min) * (r - l)
        y_pos = lambda y: b - (y - y_min) / (y_max - y_min) * (b - t)
        for step in range(5):
            y_value = y_min + (y_max - y_min) * step / 4
            y_pixel = y_pos(y_value)
            canvas.create_line(l, y_pixel, r, y_pixel, fill='#e9eef5')
            canvas.create_text(l - 7, y_pixel, text=y_format(y_value), anchor='e', fill='#64748b', font=('Segoe UI', 8))
        for step in range(5):
            x_value = x_min + (x_max - x_min) * step / 4
            canvas.create_text(x_pos(x_value), b + 15, text=str(round(x_value)), fill='#64748b', font=('Segoe UI', 8))
        canvas.create_line(l, t, l, b, fill='#94a3b8')
        canvas.create_line(l, b, r, b, fill='#94a3b8')
        canvas.create_text((l + r) / 2, height - 8, text='Generation', fill='#64748b', font=('Segoe UI', 8))
        return x_pos, y_pos, width

    def _plot_fitness(self):
        canvas = self.fitness_canvas
        h = self.history
        xs = [r['generation'] for r in h]
        series = [('best', 'Best', '#2563eb'), ('average', 'Average', '#059669'), ('worst', 'Worst', '#e47b2b')]
        axes = self._plot_axes(canvas, xs, [[r[k] for r in h] for k, _, _ in series] if h else [], lambda v: f'{v:.1f}')
        if axes is None:
            return
        xp, yp, width = axes
        for idx, (key, label, color) in enumerate(series):
            points = [(xp(r['generation']), yp(r[key])) for r in h]
            if len(points) > 1:
                canvas.create_line(*[coord for p in points for coord in p], fill=color, width=2, smooth=False)
            elif points:
                x, y = points[0]
                canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline=color)
            canvas.create_line(65 + idx * 110, 9, 85 + idx * 110, 9, fill=color, width=3)
            canvas.create_text(90 + idx * 110, 9, text=label, anchor='w', fill='#475569', font=('Segoe UI', 8))

    def _plot_mutation(self):
        canvas = self.mutation_canvas
        h = self.history
        xs = [r['generation'] for r in h]
        values = [r['mutation_rate_next'] for r in h]
        axes = self._plot_axes(canvas, xs, [values] if h else [], lambda v: f'{v:.3g}')
        if axes is None:
            return
        xp, yp, _ = axes
        for i in range(len(h) - 1):
            x1, x2 = xp(xs[i]), xp(xs[i + 1])
            y1, y2 = yp(values[i]), yp(values[i + 1])
            canvas.create_line(x1, y1, x2, y1, fill='#7c3aed', width=2)
            canvas.create_line(x2, y1, x2, y2, fill='#7c3aed', width=2)
        if h and len(h) == 1:
            x, y = xp(xs[0]), yp(values[0])
            canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill='#7c3aed', outline='#7c3aed')


if __name__ == '__main__':
    ScheduleApp().mainloop()

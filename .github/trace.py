import re
p = "stage/recorder.py"; s = open(p, encoding="utf-8").read()
s = s.replace("""        if self.held and t - self.held_t >= self.hold:
            self._place(t)
        d =""", """        self.log = getattr(self, "log", [])
        if self.held and t - self.held_t >= self.hold:
            self._place(t)
        self.log.append(("push", round(t - self.t0, 4), n, self.pos, round((t - self.t0) * self.sr - (self.pos + n)), self.align, len(self.held), self.m_win, round(time.perf_counter() - self.t0, 4)))
        d =""", 1)
s = s.replace("""    def finish(self, n_total):
""", """    def finish(self, n_total):
        import json, os
        open(os.environ["TRACE"], "a").write(json.dumps(dict(n_total=n_total, pos=self.pos, silence=self.silence, log=self.log)) + "\\n")
""", 1)
s = s.replace("""            self._silence(behind - 0.1 * self.sr)
            self.align = True""", """            self._silence(behind - 0.1 * self.sr)
            self.align = True
            self.log = getattr(self, "log", []) + [("tick-silence", round(now - self.t0, 4), behind)]""", 1)
open(p, "w", encoding="utf-8").write(s)

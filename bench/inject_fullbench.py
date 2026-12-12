"""Inject the full benchmark section into the report body."""
import re, json

body = open("reports/nanodisco_report_body.html").read()
rowsjs = open("bench/fullbench_rows.js").read().strip()
curvesjs = open("bench/fullcurves.js").read().strip()
curve_series = 'const fullSeries = { NanoDisco: { label: "NanoDisco v4 (zero-shot, 3 seeds)", color: chartColors[0] }, DiscoRL: { label: "DiscoRL Disco103", color: chartColors[2] } };'
rowsjs = rowsjs + "\n" + curvesjs + "\n" + curve_series

# data declaration: insert after pixelCurves/pixelSeries area — put before qualityRows decl
anchor = "const qualityRows = ["
assert anchor in body
body = body.replace(anchor, rowsjs + "\n\n" + anchor, 1)

section = '''
      <Text size={17} className="font-semibold" style={{marginTop:10}}>Full breadth benchmark — every environment, both systems, all stats</Text>
      <Text size={13}>
        Complete head-to-head: NanoDisco v4 (shipped artifact, zero-shot on every env — it has never
        trained on any pixel, bsuite, or control environment) versus Disco103 (released weights in
        DeepMind's own harness, in-distribution for Atari-class games). Reward rate is mean greedy
        evaluation reward per environment step; NanoDisco stats are mean ± std over 3 seeds at the
        stated interaction budget with wall time per single-seed run; Disco103 is its standard
        single-run protocol. Budgets: 250k interactions for the original six-env suite, 100k for the
        breadth extension (learning saturates well before 100k in these small envs; both systems
        truncated to the same budget per env). Random is a uniform-random policy measured in the
        same harness.
      </Text>
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Environment</TableHead>
            <TableHead>Budget</TableHead>
            <TableHead>Random</TableHead>
            <TableHead>Nano final</TableHead>
            <TableHead>Nano peak</TableHead>
            <TableHead>Disco final</TableHead>
            <TableHead>Disco peak</TableHead>
            <TableHead>Nano wall</TableHead>
            <TableHead>Disco wall</TableHead>
            <TableHead>Speedup</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {fullBenchRows.map((r) => (
            <TableRow key={r.env}>
              <TableCell>{r.env}</TableCell>
              <TableCell>{r.budget}k</TableCell>
              <TableCell>{r.random}</TableCell>
              <TableCell>{r.nanoFinal}±{r.nanoStd}</TableCell>
              <TableCell>{r.nanoPeak}</TableCell>
              <TableCell>{r.discoFinal}</TableCell>
              <TableCell>{r.discoPeak}</TableCell>
              <TableCell>{r.nanoWall}</TableCell>
              <TableCell>{r.discoWall}</TableCell>
              <TableCell>{r.speedup}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      {Object.keys(fullCurves).map((env) => (
        <div key={env}>
          <Text size={13} className="text-secondary" style={{marginTop:6}}>{env} — greedy reward rate vs interactions (thousands)</Text>
          <ChartContainer config={fullSeries} style={{ height: 160, width: "100%" }}>
            <LineChart data={fullCurves[env]}>
              <ChartGrid />
              <ChartXAxis dataKey="x" />
              <ChartYAxis />
              <ChartTooltip content={<ChartTooltipContent />} />
              <ChartLine dataKey="NanoDisco" strokeWidth={2} dot={false} connectNulls />
              <ChartLine dataKey="DiscoRL" strokeWidth={2} dot={false} connectNulls strokeDasharray="5 3" />
            </LineChart>
          </ChartContainer>
        </div>
      ))}
      <Text size={13} style={{marginTop:4}}>
        FULLBENCH_VERDICT
      </Text>
'''

anchor2 = '<Text size={17} className="font-semibold" style={{marginTop:8}}>Architecture: what was discovered</Text>'
assert anchor2 in body
body = body.replace(anchor2, section + "\n      " + anchor2, 1)
open("reports/nanodisco_report_body.html", "w").write(body)
print("injected")

// The form only generates instructions. It never executes a command.
const skillTasks = {
  'projected-hf': 'Specify the microscopic and active bases, one-body Hamiltonian, interaction vertices, reference density, filling, temperature, and required seeds. Build the complete Hartree and Fock kernels using the backend and normalization required by the skill.',
  'hartree-fock-kp': 'Specify the continuum Hamiltonian, basis ordering, interaction, actual/reference density, integration measure, filling, temperature, seeds, and required mesh/cutoff checks. Declare whether the momentum integration is two-dimensional or a justified radial reduction.',
  'hartree-fock-realspace': 'Specify the lattice, positions, hopping signs, boundary conditions, onsite U and every nonlocal V pair, filling, temperature, candidate orders, and required cells and meshes. Retain all spin components unless a restriction is explicitly part of the problem.',
  'hartree-fock-folded-plane-wave': 'Specify the folded one-body Hamiltonian, full plane-wave basis and cutoff, interaction, density vertices, filling, temperature, seeds, and mini-Brillouin-zone mesh. Validate translation/Fourier conventions and any sparse implementation against the dense reference.'
};
const hostNames = {codex: 'Codex', claude: 'Claude Code', other: 'the active agent application'};
const cleanPath = value => value.trim().replace(/\\/g, '/').replace(/\/+$/, '') || '.';
const relativePath = value => !/^(?:[A-Za-z]:|\/|~)/.test(value);
const joinPath = (base, tail) => base === '.' ? tail : base + '/' + tail;
// Both inputs are relative to the first session. Rebase references for the
// computation session, which starts inside the calculation folder.
const pathFromFolder = (folder, target) => {
  const parts = value => value.split('/').reduce((result, part) => {
    if (!part || part === '.') return result;
    if (part === '..' && result.length && result[result.length - 1] !== '..') result.pop();
    else result.push(part);
    return result;
  }, []);
  const from = parts(folder), to = parts(target);
  const parents = value => value.findIndex(part => part !== '..') < 0
    ? value.length : value.findIndex(part => part !== '..');
  // This layout would require the unknown name of the starting directory.
  // Use the installed task's collection path instead of guessing that name.
  if (parents(from) > parents(to)) return null;
  let common = 0;
  while (common < from.length && common < to.length && from[common] === to[common]) common++;
  return [...Array(from.length - common).fill('..'), ...to.slice(common)].join('/') || '.';
};
// Single-quoted literals work in Bash and PowerShell. The form rejects embedded
// apostrophes, whose escaping differs between those shells; JSON is not quoting.
const shownCommand = args => args.map(x => /^[A-Za-z0-9_./=-]+$/.test(x) ? x : "'" + x + "'").join(' ');

function updatePrompt() {
  const skill = $('skill').value;
  const host = $('host').value;
  $('hooksYes').disabled = host === 'other';
  if (host === 'other') $('useHooks').value = 'no';
  const useHooks = $('useHooks').value === 'yes';
  const installHooks = useHooks && $('hookSetup').value === 'install';
  $('hookSetupField').hidden = !useHooks;
  $('installationSection').hidden = !installHooks;
  $('workflowCommands').hidden = !useHooks;
  $('computationLabel').textContent = installHooks
    ? '2 · Computation prompt for the new session · editable'
    : 'Computation prompt · editable';
  $('computationHint').textContent = useHooks
    ? (installHooks
      ? 'After installation succeeds, open a new session in the calculation folder, complete any required hook review, then paste this prompt.'
      : 'Paste into a session in the prepared calculation folder, with hooks enabled.')
    : 'Paste into your agent chat to use the selected skill as a trusted scientific reference.';
  $('hostHint').textContent = useHooks
    ? `${skill}: scientific reference + shared workflow with ${hostNames[host]} hooks. `
      + (installHooks
        ? 'Use the installation prompt first, then open a new session in the calculation folder for computation.'
        : 'Hooks are already installed; only the computation prompt is needed.')
    : (host === 'other' ? 'This guide supports native hooks for Codex and Claude Code. ' : '')
      + `${skill}: trusted scientific reference only. No shared workflow or hooks.`;
  const collection = cleanPath($('collection').value);
  const task = cleanPath($('taskFolder').value);
  const specification = cleanPath($('specification').value);
  const postprocessor = cleanPath($('postprocessor').value);
  const paths = [collection, task, specification, postprocessor];
  const valid = paths.every(relativePath) && paths.every(x => !/[\r\n']/.test(x));
  $('pathError').hidden = valid;
  $('copyPrompt').disabled = !valid;
  $('copyInstallPrompt').disabled = !valid || !installHooks;
  if (!valid) {
    $('generatedPrompt').value = 'Use relative folder and file paths without line breaks or apostrophes for these generated Bash/PowerShell commands. Keep the skill collection and calculation on the same filesystem volume, and move their common layout together.';
    $('installPrompt').value = '';
    $('commands').textContent = '';
    return;
  }
  const additionalTask = $('physicalTask').value.trim();
  const additionalRequirements = additionalTask ? '\n\nAdditional requirements:\n' + additionalTask : '';
  if (!useHooks) {
    $('installPrompt').value = '';
    $('commands').textContent = '';
    $('generatedPrompt').value = `Use the ${skill} skill as a trusted scientific reference to complete ${specification} and its required outputs, using ${postprocessor} for postprocessing.

From this session's starting directory:
- Skill: ${joinPath(collection, skill + '/SKILL.md')}
- Calculation folder: ${task}

Read the skill and its scientific references. Work in the calculation folder, where the specification and postprocessor paths apply. Do not use the shared workflow or hooks.${additionalRequirements}`;
    return;
  }
  const entry = joinPath(collection, 'HF_WORKFLOW.py');
  const taskCollection = pathFromFolder(task, collection);
  const taskEntry = taskCollection === null ? null : joinPath(taskCollection, 'HF_WORKFLOW.py');
  const statusCommand = taskEntry === null ? null
    : shownCommand(['python', taskEntry, 'status', '--task', 'hf_task.json']);
  const references = taskCollection === null
    ? `Read hf_task.json to resolve its collection path relative to this folder, then read WORKFLOW.md and ${skill}/SKILL.md in that collection.`
    : `Paths relative to this calculation folder:
- Skill: ${joinPath(taskCollection, skill + '/SKILL.md')}
- Workflow: ${joinPath(taskCollection, 'WORKFLOW.md')}`;
  const setup = shownCommand(['python', entry, 'setup', '--project', task, '--skill', skill, '--harness', host]);
  $('installPrompt').value = installHooks ? `Install the HF workflow hooks for ${hostNames[host]} and ${skill}. This session is for installation only.

Paths from this session's starting directory:
- Collection: ${collection}
- Calculation folder: ${task}

Read ${joinPath(collection, 'WORKFLOW.md')} for installation requirements. Using the intended Python environment, run ${setup}. Report whether setup succeeded, the selected Python executable, and the hook settings file. Installation checks do not prove native activation.

Stop after installation; leave the scientific adapter and computation for the next session. Tell me to open a new ${hostNames[host]} session in the calculation folder, complete any required hook review/trust, and paste the computation prompt.` : '';
  const commandList = [
    ...(installHooks ? ['# Installation session, from the starting directory:', setup] : []),
    '# In the prepared calculation folder, after completing the adapter:',
    'python hf_smoke.py',
    'python hf_run.py',
    statusCommand ? '# From the calculation folder, inspect current evidence:'
      : '# From the original workspace directory, inspect current evidence:',
    statusCommand || shownCommand(['python', entry, 'status', '--task', joinPath(task, 'hf_task.json')]),
    '# From the calculation folder, after acceptance:',
    'python hf_postprocess.py'
  ];
  $('commands').textContent = commandList.join('\n');
  $('generatedPrompt').value = `Use the ${skill} skill with the shared workflow and ${hostNames[host]} hooks to complete the calculation and outputs specified in ${specification}, using the supplied ${postprocessor} postprocessor.

Start this session in the prepared calculation folder.
${references}
Read both documents and follow their requirements, including the skill's linked scientific references.

Use the Python environment recorded in .hf/setup_environment.json. Confirm hf_task.json points to this collection and skill. Hooks are installed; verify their native feedback.

Complete hf_task.json and case_adapter.py. Set specification to ${JSON.stringify([specification])} and postprocess to ${JSON.stringify(postprocessor)}; declare the problem's required inputs, starts, checks, and tolerances.

Run hf_smoke.py and hf_run.py as separate tool calls; wait for completion and inspect their reports. Follow the workflow's self-check and repair policy: preserve attempts, record diagnoses in memory.md, and allow at most eight repair cycles after the initial attempt.

${statusCommand ? 'Run ' + statusCommand : "Run the collection's HF_WORKFLOW.py status --task hf_task.json"} to check current evidence. After acceptance, run hf_postprocess.py and report the results and unresolved limitations.${additionalRequirements}`;
}

let previousTask = skillTasks[$('skill').value];
$('physicalTask').value = previousTask;
['skill', 'host', 'useHooks', 'hookSetup', 'collection', 'taskFolder', 'specification', 'postprocessor', 'physicalTask'].forEach(id => {
  $(id).addEventListener('input', () => {
    if (id === 'skill') {
      const next = skillTasks[$('skill').value];
      if ($('physicalTask').value === previousTask) $('physicalTask').value = next;
      previousTask = next;
    }
    updatePrompt();
  });
});
$('copyPrompt').addEventListener('click', () => copyText($('generatedPrompt').value));
$('copyInstallPrompt').addEventListener('click', () => copyText($('installPrompt').value));
updatePrompt();

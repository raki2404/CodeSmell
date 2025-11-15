import * as vscode from 'vscode';
import * as fs from 'fs';
import * as path from 'path';
import * as cp from 'child_process';
import PDFDocument = require('pdfkit');

let lastAnalysisResult: any = null;
let suggestionPanel: vscode.WebviewPanel | undefined;

export function activate(context: vscode.ExtensionContext) {
    console.log('Congratulations, CodeSmell is now active!');
    const codeSmellViewProvider = new CodeSmellViewProvider(context);

    context.subscriptions.push(
        vscode.commands.registerCommand('codesmell.analyseProject', async (smelltype: string) => {
            const workspaceFolders = vscode.workspace.workspaceFolders;
            if (!workspaceFolders || workspaceFolders.length === 0) {
                vscode.window.showErrorMessage("No workspace folder is open!");
                return;
            }
            const folderPath = workspaceFolders[0].uri.fsPath;

            vscode.commands.executeCommand('workbench.view.extension.codesmell');

            try {
                const analysisResult = await vscode.window.withProgress({
                    location: { viewId: "codesmell.sidebar" },
                    title: "",
                    cancellable: false
                }, async () => {
                    const result = await runPythonAnalysis(folderPath, smelltype);
                    return result;
                });

                lastAnalysisResult = analysisResult; // store for download

                if (codeSmellViewProvider.currentWebview) {
                    codeSmellViewProvider.currentWebview.webview.postMessage({
                        type: 'analysisResult',
                        data: analysisResult
                    });
                }
            } catch (err) {
                if (err instanceof Error) vscode.window.showErrorMessage(err.message);
            }
        })
    );

    context.subscriptions.push(
        vscode.window.registerWebviewViewProvider('codesmell.sidebar', codeSmellViewProvider)
    );
}

export function deactivate() {}

class CodeSmellViewProvider implements vscode.WebviewViewProvider {
    public static readonly viewType = 'codesmell.sidebar';
    public currentWebview: vscode.WebviewView | undefined;

    constructor(private readonly context: vscode.ExtensionContext) {}

    public resolveWebviewView(webviewView: vscode.WebviewView) {
        this.currentWebview = webviewView;
        webviewView.webview.options = {
            enableScripts: true,
            localResourceRoots: [this.context.extensionUri]
        };

        webviewView.webview.html = this.getHtmlForWebview(webviewView.webview);

        webviewView.webview.onDidReceiveMessage(message => {
            switch (message.command) {
                case 'analyseProject':
                    const smelltype = message.smelltype;
                    vscode.commands.executeCommand('codesmell.analyseProject', smelltype);
                    break;
                case 'navigateAndSuggest':
                    const file: string = message.data.file;
                    const className: string = message.data.class;
                    const suggestion: string = message.data.suggestion;
                    navigateAndShowSuggestion(file, className, suggestion);
                    break;
                 case 'downloadReport':
                    if (lastAnalysisResult) {
                        saveReport(lastAnalysisResult);
                    } else {
                        vscode.window.showWarningMessage("No analysis results available to download.");
                    }
                    break;
            }
        });
    }

    private getHtmlForWebview(webview: vscode.Webview): string {
        const nonce = getNonce();
        const htmlPath = path.join(this.context.extensionPath, 'media', 'sidebar.html');
        let html = fs.readFileSync(htmlPath, 'utf8');

        const stylePath = vscode.Uri.file(path.join(this.context.extensionPath, 'media', 'styles.css'));
        const styleUri = webview.asWebviewUri(stylePath);

        html = html.replace(/{{nonce}}/g, nonce);
        html = html.replace(/{{styleUri}}/g, styleUri.toString());
        return html;
    }
}

function focusOnClassOrInterface(file: string, className: string) {
    if (!file || !className) {
        vscode.window.showErrorMessage("File or class information missing.");
        return;
    }

    const fileUri = vscode.Uri.file(file);
    vscode.workspace.openTextDocument(fileUri).then(doc => {
        const text = doc.getText();
        const regex = new RegExp(`\\b(?:class|interface)\\s+${escapeRegExp(className)}\\b`);
        const lines = text.split(/\r?\n/);

        let lineNumber: number | undefined = undefined;
        for (let i = 0; i < lines.length; i++) {
            if (regex.test(lines[i])) {
                lineNumber = i;
                break;
            }
        }

        if (lineNumber === undefined) {
            vscode.window.showErrorMessage(`Class or interface "${className}" not found in file ${file}.`);
            return;
        }

        vscode.window.showTextDocument(doc).then(editor => {
            const range = new vscode.Range(lineNumber, 0, lineNumber, 0);
            editor.revealRange(range, vscode.TextEditorRevealType.InCenter);
        });
    }, error => {
        vscode.window.showErrorMessage(`File ${file} not found.`);
    });
}

function escapeRegExp(text: string): string {
    return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function getNonce() {
    let text = '';
    const possible = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
    for (let i = 0; i < 32; i++) {
        text += possible.charAt(Math.floor(Math.random() * possible.length));
    }
    return text;
}

function runPythonAnalysis(targetPath: string, smelltype: string): Promise<any> {
    return new Promise((resolve, reject) => {
        const venvPath = path.join(__dirname, "..", "..", '.venv');
        let pythonExecutable = process.platform === 'win32'
            ? path.join(venvPath, 'Scripts', 'python.exe')
            : path.join(venvPath, 'bin', 'python');

        if (!fs.existsSync(pythonExecutable)) {
            vscode.window.showErrorMessage(`Virtual environment not found at ${pythonExecutable}. Please set up the virtual environment.`);
            return reject("Virtual environment not found.");
        }

        const pythonScriptPath = path.join(__dirname, '..', "..", 'codesmell_script.py');
        const args = [pythonScriptPath, targetPath, smelltype];

        const proc = cp.spawn(pythonExecutable, args, {});
        const outputChannel = createOutputChannelIfNotExists();
        let stdoutBuffer = "";

        vscode.window.showInformationMessage("Code Smell Analysis started", "Show Logs").then(selection => {
            if (selection === "Show Logs") {
                outputChannel.show(true);
            }
        });

        proc.stdout.on('data', (data: Buffer) => {
            const text = data.toString();
            stdoutBuffer += text;
            outputChannel.append(text);
        });

        proc.stderr.on('data', (data: Buffer) => {
            const text = data.toString();
            outputChannel.append(`[stderr] ${text}`);
        });

        proc.on('close', (code: number) => {
            cleanupTmpFolder();
            if (code !== 0) {
                return reject(`Process exited with code ${code}`);
            }
            try {
                // ensure only JSON remains
                const jsonStart = stdoutBuffer.indexOf("[");
                const jsonEnd = stdoutBuffer.lastIndexOf("]");
                if (jsonStart === -1 || jsonEnd === -1) {
                    return reject("No valid JSON found in Python output.");
                }

                const jsonString = stdoutBuffer.substring(jsonStart, jsonEnd + 1);
                const result = JSON.parse(jsonString);
                resolve(result);
            } catch (err) {
                reject(`Failed to parse output: ${err}`);
            }
        });

        proc.on('error', (err: any) => {
            cleanupTmpFolder();
            reject(`Error starting process: ${err}`);
        });
    });
}



function createOutputChannelIfNotExists(): vscode.OutputChannel {
    return OutputChannel.getOutputChannel();
}

class OutputChannel {
    private static _outputChannel = vscode.window.createOutputChannel("CodeSmell");
    static getOutputChannel(): vscode.OutputChannel {
        this._outputChannel.clear();
        return OutputChannel._outputChannel;
    }
}

function cleanupTmpFolder() {
    const tmpFolderPath = path.join('..', '..', 'ck_output');
    if (fs.existsSync(tmpFolderPath)) {
        try {
            fs.rmSync(tmpFolderPath, { recursive: true, force: true });
            console.log(`Temporary folder deleted: ${tmpFolderPath}`);
        } catch (err) {
            console.error(`Failed to delete temporary folder: ${err}`);
        }
    }
}

async function saveReport(data: any) {
    const uri = await vscode.window.showSaveDialog({
        filters: { 'PDF': ['pdf'] },
        defaultUri: vscode.Uri.file('codesmell_report.pdf')
    });

    if (!uri) {
        return;
    }

    const doc = new PDFDocument();
    const stream = fs.createWriteStream(uri.fsPath);
    doc.pipe(stream);

    // ===== Title =====
    doc.fontSize(18).font("Helvetica-Bold").text("Code Smell Report", { align: 'center' });
    doc.moveDown(2);

    // ===== Per-Class Details =====
    data.forEach((item: any, index: number) => {
        // Separator line between classes
        if (index > 0) {
            doc.moveDown(1);
            doc.moveTo(doc.page.margins.left, doc.y)
               .lineTo(doc.page.width - doc.page.margins.right, doc.y)
               .stroke();
            doc.moveDown(1);
        }

        // Class name in bold
        doc.fontSize(14).font("Helvetica-Bold").text(`Class: ${item.class}`);
        doc.moveDown(0.3);

        // Smell in normal font
        doc.fontSize(12).font("Helvetica").text(`Smell: ${item.smell}`);
        doc.moveDown(0.5);

        // Suggestion section
        doc.fontSize(12).font("Helvetica-Bold").text("Suggestion:");
        doc.font("Helvetica");

        let suggestion = item.suggestion || "";
        const parts = suggestion.split(/(\*\*.*?\*\*)/g);

        parts.forEach((part: string) => {
            if (part.startsWith("**") && part.endsWith("**")) {
                doc.font("Helvetica-Bold").text(part.slice(2, -2), { continued: true });
                doc.font("Helvetica");
            } else {
                doc.text(part.replace(/\\n/g, "\n"), { continued: true });
            }
        });

        doc.text("\n"); // end suggestion section
    });

    doc.end();

    await new Promise<void>((resolve) => {
        stream.on("finish", () => resolve());
    });

    vscode.window.showInformationMessage(`Report saved to ${uri.fsPath}`);
}


async function navigateAndShowSuggestion(file: string, className: string, suggestion: string) {
    // 🔹 Step 1: Open the file and navigate
    const doc = await vscode.workspace.openTextDocument(file);
    const editor = await vscode.window.showTextDocument(doc, vscode.ViewColumn.One);

    // (optional: add logic here to jump to class definition inside file)

    // 🔹 Step 2: Create Suggestion Panel beside it
    if (suggestionPanel) {
        suggestionPanel.dispose(); // close old panel
    }

    suggestionPanel = vscode.window.createWebviewPanel(
        "suggestionPanel",
        `Suggestion: ${className}`,
        vscode.ViewColumn.Beside, // always on the right
        { enableScripts: true }
    );

    suggestionPanel.webview.html = getSuggestionHtml(className, suggestion);

    // 🔹 Step 3: Close panel when the file is closed
    const closeWatcher = vscode.workspace.onDidCloseTextDocument((closedDoc) => {
        if (closedDoc.uri.fsPath === file && suggestionPanel) {
            suggestionPanel.dispose();
            suggestionPanel = undefined;
            closeWatcher.dispose();
        }
    });
}

function getSuggestionHtml(className: string, suggestion: string): string {
    return `
    <html>
      <body style="font-family: sans-serif; padding: 1em;">
        <h2>💡 Suggestion for <code>${className}</code></h2>
        <p>${suggestion
            .replace(/\*\*(.*?)\*\*/g, "<b>$1</b>")
            .replace(/\n/g, "<br>")}
        </p>
      </body>
    </html>`;
}


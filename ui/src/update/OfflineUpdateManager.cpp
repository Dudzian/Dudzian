#include "OfflineUpdateManager.hpp"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLoggingCategory>
#include <QProcess>

#include "license/LicenseActivationController.hpp"

Q_LOGGING_CATEGORY(lcOfflineUpdates, "bot.shell.update.offline")

namespace {
constexpr auto kManifestFileName = "manifest.json";
constexpr auto kInstalledStateFileName = ".installed-updates.json";
constexpr qint64 kMetadataLimit = 1024 * 1024;

QJsonObject readObject(const QString& path)
{
    const QFileInfo info(path);
    if (!info.isFile() || info.isSymLink() || info.size() > kMetadataLimit)
        return {};
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        return {};
    const QByteArray data = file.read(kMetadataLimit + 1);
    if (data.size() > kMetadataLimit)
        return {};
    return QJsonDocument::fromJson(data).object();
}
}

OfflineUpdateManager::OfflineUpdateManager(QObject* parent)
    : QObject(parent)
{
}

void OfflineUpdateManager::setPackagesDirectory(const QString& path)
{
    const QString normalized = QDir::cleanPath(QDir::current().absoluteFilePath(path));
    if (m_packagesDir == normalized)
        return;
    m_packagesDir = normalized;
}

void OfflineUpdateManager::setInstallDirectory(const QString& path)
{
    const QString normalized = QDir::cleanPath(QDir::current().absoluteFilePath(path));
    if (m_installDir == normalized)
        return;
    m_installDir = normalized;
}

void OfflineUpdateManager::setStateFilePath(const QString& path)
{
    const QString normalized = QDir::cleanPath(QDir::current().absoluteFilePath(path));
    if (m_stateFile == normalized)
        return;
    m_stateFile = normalized;
}

void OfflineUpdateManager::setLicenseController(LicenseActivationController* controller)
{
    if (m_licenseController == controller)
        return;
    m_licenseController = controller;
}

void OfflineUpdateManager::setFingerprintOverride(const QString& fingerprint)
{
    if (m_fingerprintOverride == fingerprint)
        return;
    m_fingerprintOverride = fingerprint;
}

void OfflineUpdateManager::setTpmEvidencePath(const QString& path)
{
    const QString normalized = QDir::cleanPath(QDir::current().absoluteFilePath(path));
    if (m_tpmEvidencePath == normalized)
        return;
    m_tpmEvidencePath = normalized;
}

bool OfflineUpdateManager::refresh()
{
    if (m_packagesDir.isEmpty()) {
        m_lastError = tr("Nie skonfigurowano katalogu pakietów aktualizacji.");
        Q_EMIT lastErrorChanged();
        return false;
    }

    QString errorMessage;
    const QList<UpdatePackage> packages = loadPackages(&errorMessage);
    if (!errorMessage.isEmpty()) {
        m_lastError = errorMessage;
        Q_EMIT lastErrorChanged();
        return false;
    }

    QVariantList available;
    for (const UpdatePackage& pkg : packages) {
        QVariantMap item = pkg.metadata;
        item.insert(QStringLiteral("id"), pkg.id);
        item.insert(QStringLiteral("version"), pkg.version);
        item.insert(QStringLiteral("fingerprint"), pkg.fingerprint);
        item.insert(QStringLiteral("differential"), pkg.differential);
        if (!pkg.baseId.isEmpty())
            item.insert(QStringLiteral("baseId"), pkg.baseId);
        available.append(item);
    }

    if (available != m_availableUpdates) {
        m_availableUpdates = available;
        Q_EMIT availableUpdatesChanged();
    }

    if (!loadState())
        qCWarning(lcOfflineUpdates) << "Nie udało się załadować stanu aktualizacji" << m_stateFile;

    return true;
}

void OfflineUpdateManager::setTrustedUpdateBackend(const QString& python, const QString& keyFile)
{
    m_updatePython = python;
    m_updateKeyFile = keyFile;
}

bool OfflineUpdateManager::applyUpdate(const QString& packageId, const QString& version)
{
    if (m_busy || packageId.trimmed().isEmpty())
        return false;
    const UpdatePackage package = packageById(packageId, version);
    if (package.id.isEmpty())
        return failOperation(packageId, tr("Pakiet %1 nie został znaleziony.").arg(packageId));
    return installPackage(package);
}

bool OfflineUpdateManager::rollbackUpdate(const QString& packageId)
{
    if (m_busy || packageId.trimmed().isEmpty())
        return false;
    return runPublication(QStringLiteral("remove-record"), packageId, {});
}

bool OfflineUpdateManager::applyDifferentialPatch(const QString& baseId, const QString& patchId,
                                                   const QString& baseVersion, const QString& patchVersion)
{
    if (m_busy || baseId.trimmed().isEmpty() || patchId.trimmed().isEmpty())
        return false;
    const UpdatePackage patch = packageById(patchId, patchVersion);
    if (patch.id.isEmpty())
        return failOperation(patchId, tr("Nie znaleziono jednoznacznej wersji łatki."));
    return installPackage(patch, baseId, baseVersion);
}

bool OfflineUpdateManager::installPackage(const UpdatePackage& package, const QString& baseId,
                                          const QString& baseVersion)
{
    const QString fingerprint = deviceFingerprint();
    if (fingerprint.isEmpty())
        return failOperation(package.id, tr("Brak fingerprintu urządzenia."));

    QStringList arguments{
        QStringLiteral("--packages-root=") + m_packagesDir,
        QStringLiteral("--package-dir=") + package.path,
        QStringLiteral("--package-version=") + package.version,
        QStringLiteral("--fingerprint=") + fingerprint,
    };
    if (!baseId.isEmpty())
        arguments.append(QStringLiteral("--base-id=") + baseId);
    if (!baseVersion.isEmpty())
        arguments.append(QStringLiteral("--base-version=") + baseVersion);
    if (!m_tpmEvidencePath.isEmpty())
        arguments.append(QStringLiteral("--tpm-evidence=") + m_tpmEvidencePath);
    if (!runPublication(QStringLiteral("install"), package.id, arguments))
        return false;
    Q_EMIT updateProgress(package.id, 1.0);
    Q_EMIT updateCompleted(package.id);
    return true;
}

bool OfflineUpdateManager::failOperation(const QString& packageId, const QString& message)
{
    m_lastError = message;
    Q_EMIT lastErrorChanged();
    Q_EMIT updateFailed(packageId, message);
    return false;
}

bool OfflineUpdateManager::runPublication(const QString& operation, const QString& packageId,
                                         QStringList arguments)
{
    if (m_installDir.isEmpty() || m_updateKeyFile.isEmpty())
        return failOperation(packageId, tr("Skonfiguruj katalog instalacji i zaufany plik klucza HMAC."));
    const QFileInfo interpreter(m_updatePython);
    if (!interpreter.isAbsolute() || !interpreter.isFile() || !interpreter.isExecutable())
        return failOperation(packageId, tr("Skonfiguruj zaufany interpreter aktualizacji Qt."));

    QStringList command{
        QStringLiteral("-I"), QStringLiteral("-m"), QStringLiteral("scripts.qt_offline_update"),
        operation,
        QStringLiteral("--install-dir=") + m_installDir,
        QStringLiteral("--key-file=") + m_updateKeyFile,
        QStringLiteral("--package-id=") + packageId,
    };
    if (!m_stateFile.isEmpty())
        command.append(QStringLiteral("--legacy-state=") + m_stateFile);
    command.append(arguments);

    setBusy(true);
    QProcess process;
    process.setProgram(interpreter.absoluteFilePath());
    process.setArguments(command);
    process.start();
    const bool started = process.waitForStarted();
    if (started)
        process.closeWriteChannel();
    const bool completed = started && process.waitForFinished(-1);
    setBusy(false);
    if (!completed || process.exitStatus() != QProcess::NormalExit)
        return failOperation(packageId, tr("Nie udało się ukończyć procesu aktualizacji Qt."));
    if (process.exitCode() != 0) {
        const QString reason = QString::fromUtf8(process.readAllStandardError().left(2048)).trimmed();
        return failOperation(packageId, reason.isEmpty() ? tr("Aktualizacja Qt została odrzucona.") : reason);
    }

    if (!m_lastError.isEmpty()) {
        m_lastError.clear();
        Q_EMIT lastErrorChanged();
    }
    refresh();
    return true;
}

QVariantMap OfflineUpdateManager::describeUpdate(const QString& packageId) const
{
    const UpdatePackage pkg = packageById(packageId);
    QVariantMap map;
    if (pkg.id.isEmpty())
        return map;
    map = pkg.metadata;
    map.insert(QStringLiteral("id"), pkg.id);
    map.insert(QStringLiteral("version"), pkg.version);
    map.insert(QStringLiteral("fingerprint"), pkg.fingerprint);
    map.insert(QStringLiteral("differential"), pkg.differential);
    if (!pkg.baseId.isEmpty())
        map.insert(QStringLiteral("baseId"), pkg.baseId);
    return map;
}

void OfflineUpdateManager::setBusy(bool busy)
{
    if (m_busy == busy)
        return;
    m_busy = busy;
    Q_EMIT busyChanged();
}

QString OfflineUpdateManager::deviceFingerprint() const
{
    QString fingerprint = m_fingerprintOverride.trimmed();
    if (fingerprint.isEmpty() && m_licenseController) {
        fingerprint = m_licenseController->expectedFingerprint().trimmed();
        if (fingerprint.isEmpty())
            fingerprint = m_licenseController->licenseFingerprint().trimmed();
    }
    return fingerprint;
}

bool OfflineUpdateManager::loadState()
{
    const QString current = QDir(m_installDir).filePath(QString::fromLatin1(kInstalledStateFileName));
    const QFileInfo currentInfo(current);
    const QString path = currentInfo.exists() || currentInfo.isSymLink() ? current : m_stateFile;
    if (path.isEmpty() || (!QFileInfo::exists(path) && !QFileInfo(path).isSymLink()))
        return true;

    const QJsonObject root = readObject(path);
    const QJsonValue installed = root.value(QStringLiteral("installed"));
    if (!installed.isArray())
        return false;
    const QVariantList installedList = installed.toArray().toVariantList();
    if (installedList != m_installedUpdates) {
        m_installedUpdates = installedList;
        Q_EMIT installedUpdatesChanged();
    }
    return true;
}

QList<OfflineUpdateManager::UpdatePackage> OfflineUpdateManager::loadPackages(QString* errorMessage) const
{
    QList<UpdatePackage> packages;
    const QDir dir(m_packagesDir);
    if (!dir.exists()) {
        if (errorMessage)
            *errorMessage = tr("Katalog aktualizacji %1 nie istnieje.").arg(m_packagesDir);
        return packages;
    }

    const QFileInfoList entries = dir.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot | QDir::NoSymLinks);
    for (const QFileInfo& info : entries) {
        const QString manifestPath = QDir(info.absoluteFilePath()).filePath(QString::fromLatin1(kManifestFileName));
        const QJsonObject root = readObject(manifestPath);
        if (root.isEmpty())
            continue;
        UpdatePackage package;
        package.path = info.absoluteFilePath();
        package.id = root.value(QStringLiteral("id")).toString();
        package.version = root.value(QStringLiteral("version")).toString();
        if (package.id.isEmpty() || package.version.isEmpty())
            continue;

        const QJsonObject metadata = root.value(QStringLiteral("metadata")).toObject();
        package.fingerprint = root.value(QStringLiteral("fingerprint")).toString(
            metadata.value(QStringLiteral("fingerprint")).toString());
        package.differential = root.value(QStringLiteral("differential")).toBool(
            metadata.value(QStringLiteral("differential")).toBool());
        package.baseId = root.value(QStringLiteral("baseId")).toString(
            metadata.value(QStringLiteral("baseId")).toString());
        bool hasFull = false;
        QString diffBase;
        const QJsonArray artifacts = root.value(QStringLiteral("artifacts")).toArray();
        for (const QJsonValue& value : artifacts) {
            const QJsonObject artifact = value.toObject();
            const QString type = artifact.value(QStringLiteral("type")).toString().toLower();
            if (type == QStringLiteral("diff") || artifact.value(QStringLiteral("path")).toString() == QStringLiteral("patch.tar"))
                diffBase = artifact.value(QStringLiteral("base_id")).toString(package.baseId);
            else if (type.isEmpty() || type == QStringLiteral("full"))
                hasFull = true;
        }
        if (!hasFull && !diffBase.isEmpty()) {
            package.differential = true;
            package.baseId = diffBase;
        }
        package.metadata = root.toVariantMap();
        package.metadata.remove(QStringLiteral("signature"));
        packages.append(package);
    }

    return packages;
}

OfflineUpdateManager::UpdatePackage OfflineUpdateManager::packageById(const QString& id, const QString& version) const
{
    QString error;
    const QList<UpdatePackage> packages = loadPackages(&error);
    UpdatePackage match;
    for (const UpdatePackage& pkg : packages) {
        if (pkg.id != id || (!version.isEmpty() && pkg.version != version))
            continue;
        if (!match.id.isEmpty())
            return UpdatePackage{};
        match = pkg;
    }
    return match;
}

#pragma once

#include <QObject>
#include <QPointer>
#include <QVariantList>
#include <QVariantMap>
#include <QStringList>

class LicenseActivationController;

class OfflineUpdateManager : public QObject {
    Q_OBJECT
    Q_PROPERTY(bool busy READ busy NOTIFY busyChanged)
    Q_PROPERTY(QVariantList availableUpdates READ availableUpdates NOTIFY availableUpdatesChanged)
    Q_PROPERTY(QVariantList installedUpdates READ installedUpdates NOTIFY installedUpdatesChanged)
    Q_PROPERTY(QString lastError READ lastError NOTIFY lastErrorChanged)

public:
    explicit OfflineUpdateManager(QObject* parent = nullptr);

    bool busy() const { return m_busy; }
    QVariantList availableUpdates() const { return m_availableUpdates; }
    QVariantList installedUpdates() const { return m_installedUpdates; }
    QString lastError() const { return m_lastError; }

    void setPackagesDirectory(const QString& path);
    void setInstallDirectory(const QString& path);
    void setStateFilePath(const QString& path);
    void setLicenseController(LicenseActivationController* controller);
    void setFingerprintOverride(const QString& fingerprint);
    void setTpmEvidencePath(const QString& path);
    void setTrustedUpdateBackend(const QString& python, const QString& keyFile);

    Q_INVOKABLE bool refresh();
    Q_INVOKABLE bool applyUpdate(const QString& packageId, const QString& version = QString());
    Q_INVOKABLE bool rollbackUpdate(const QString& packageId);
    Q_INVOKABLE bool applyDifferentialPatch(const QString& baseId, const QString& patchId,
                                            const QString& baseVersion = QString(),
                                            const QString& patchVersion = QString());
    Q_INVOKABLE QVariantMap describeUpdate(const QString& packageId) const;

signals:
    void busyChanged();
    void availableUpdatesChanged();
    void installedUpdatesChanged();
    void lastErrorChanged();
    void updateProgress(const QString& packageId, double progress);
    void updateCompleted(const QString& packageId);
    void updateFailed(const QString& packageId, const QString& reason);

private:
    struct UpdatePackage {
        QString id;
        QString version;
        QString fingerprint;
        QString path;
        bool differential = false;
        QString baseId;
        QVariantMap metadata;
    };

    void setBusy(bool busy);
    bool failOperation(const QString& packageId, const QString& message);
    bool installPackage(const UpdatePackage& package, const QString& baseId = {},
                        const QString& baseVersion = {});
    bool runPublication(const QString& operation, const QString& packageId, QStringList arguments);
    QString deviceFingerprint() const;
    bool loadState();
    QList<UpdatePackage> loadPackages(QString* errorMessage) const;
    UpdatePackage packageById(const QString& id, const QString& version = QString()) const;

    QString m_packagesDir;
    QString m_installDir;
    QString m_stateFile;
    QString m_fingerprintOverride;
    QString m_tpmEvidencePath;
    QString m_updatePython;
    QString m_updateKeyFile;
    QPointer<LicenseActivationController> m_licenseController;

    bool m_busy = false;
    QVariantList m_availableUpdates;
    QVariantList m_installedUpdates;
    QString m_lastError;
};

package com.wolffsmod.waterwildlife.platform;

import org.jetbrains.annotations.Nullable;
import software.bernie.geckolib.animatable.GeoEntity;
import software.bernie.geckolib.core.animatable.instance.AnimatableInstanceCache;
import software.bernie.geckolib.core.animation.AnimatableManager;
import software.bernie.geckolib.util.GeckoLibUtil;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.syncher.EntityDataAccessor;
import net.minecraft.network.syncher.EntityDataSerializers;
import net.minecraft.network.syncher.SynchedEntityData;
import net.minecraft.world.DifficultyInstance;
import net.minecraft.world.entity.EntityDimensions;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.MobSpawnType;
import net.minecraft.world.entity.Pose;
import net.minecraft.world.entity.SpawnGroupData;
import net.minecraft.world.entity.animal.WaterAnimal;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.ServerLevelAccessor;

/**
 * The parts of a creature whose signatures differ between the two versions: GeckoLib's animation
 * classes, synchronised data, dimensions and the first spawn. Behaviour belongs in shared subclasses.
 */
public abstract class AnimatedWaterAnimal extends WaterAnimal implements GeoEntity
{
    private static final EntityDataAccessor<Float> LENGTH = SynchedEntityData.defineId(AnimatedWaterAnimal.class, EntityDataSerializers.FLOAT);
    private static final EntityDataAccessor<Boolean> MOUTH_OPEN = SynchedEntityData.defineId(AnimatedWaterAnimal.class, EntityDataSerializers.BOOLEAN);
    private static final EntityDataAccessor<Byte> POSTURE = SynchedEntityData.defineId(AnimatedWaterAnimal.class, EntityDataSerializers.BYTE);
    private static final EntityDataAccessor<Byte> VARIANT = SynchedEntityData.defineId(AnimatedWaterAnimal.class, EntityDataSerializers.BYTE);

    private final AnimatableInstanceCache cache = GeckoLibUtil.createInstanceCache(this);
    private BodyPart[] parts = {};

    protected AnimatedWaterAnimal(EntityType<? extends AnimatedWaterAnimal> type, Level level)
    {
        super(type, level);
    }

    /** The full name of the animation to play now. Asked every frame, on the client only. */
    public abstract String currentAnimation();

    /** The full name of the animation that opens its mouth, played on top of the other one, or null if it has none. */
    @Nullable
    public abstract String openMouthAnimation();

    /** How large this individual is, as a multiple of its model and of its entity type's hitbox. */
    public abstract float sizeScale();

    /** Called once for every new individual, with why it spawned and what its group shares so far. */
    protected abstract SpawnGroupData onSpawn(MobSpawnType reason, @Nullable SpawnGroupData group);

    /** Gives a very long animal pieces that are hit in place of its own box. Only its constructor may do so. */
    protected void createParts(int count)
    {
        this.parts = new BodyPart[count];
        for (int i = 0; i < count; i++)
            this.parts[i] = new BodyPart(this);
        // Client and server have to know the parts by the same numbers, so these follow the animal's own.
        setId(ENTITY_COUNTER.getAndAdd(count + 1) + 1);
    }

    /** Whether a player can hit or touch it now. */
    public abstract boolean canBeTouched();

    @Override
    public void setId(int id)
    {
        super.setId(id);
        for (int i = 0; i < this.parts.length; i++)
            this.parts[i].setId(id + i + 1);
    }

    @Override
    public boolean isMultipartEntity()
    {
        return this.parts.length > 0;
    }

    @Override
    public BodyPart[] getParts()
    {
        return this.parts;
    }

    protected float syncedLength()
    {
        return this.entityData.get(LENGTH);
    }

    protected void setSyncedLength(float length)
    {
        this.entityData.set(LENGTH, length);
        refreshDimensions();
    }

    public boolean isMouthOpen()
    {
        return this.entityData.get(MOUTH_OPEN);
    }

    public void setMouthOpen(boolean open)
    {
        this.entityData.set(MOUTH_OPEN, open);
    }

    protected int syncedPosture()
    {
        return this.entityData.get(POSTURE);
    }

    protected void setSyncedPosture(int posture)
    {
        this.entityData.set(POSTURE, (byte) posture);
    }

    protected int syncedVariant()
    {
        return this.entityData.get(VARIANT);
    }

    protected void setSyncedVariant(int variant)
    {
        this.entityData.set(VARIANT, (byte) variant);
    }

    @Override
    protected void defineSynchedData()
    {
        super.defineSynchedData();
        this.entityData.define(LENGTH, 0.0F);
        this.entityData.define(MOUTH_OPEN, false);
        this.entityData.define(POSTURE, (byte) 0);
        this.entityData.define(VARIANT, (byte) 0);
    }

    @Override
    public void onSyncedDataUpdated(EntityDataAccessor<?> key)
    {
        super.onSyncedDataUpdated(key);
        if (LENGTH.equals(key))
            refreshDimensions();
    }

    @Override
    public EntityDimensions getDimensions(Pose pose)
    {
        return super.getDimensions(pose).scale(sizeScale());
    }

    @Nullable
    @Override
    public SpawnGroupData finalizeSpawn(ServerLevelAccessor level, DifficultyInstance difficulty, MobSpawnType reason, @Nullable SpawnGroupData group, @Nullable CompoundTag tag)
    {
        return super.finalizeSpawn(level, difficulty, reason, onSpawn(reason, group), tag);
    }

    /** None, because {@link PosedModel} moves the model without them. */
    @Override
    public void registerControllers(AnimatableManager.ControllerRegistrar controllers)
    {}

    @Override
    public AnimatableInstanceCache getAnimatableInstanceCache()
    {
        return this.cache;
    }
}

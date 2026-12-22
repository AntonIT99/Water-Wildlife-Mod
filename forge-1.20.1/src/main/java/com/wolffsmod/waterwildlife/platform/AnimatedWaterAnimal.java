package com.wolffsmod.waterwildlife.platform;

import org.jetbrains.annotations.Nullable;
import software.bernie.geckolib.animatable.GeoEntity;
import software.bernie.geckolib.core.animatable.instance.AnimatableInstanceCache;
import software.bernie.geckolib.core.animation.AnimatableManager;
import software.bernie.geckolib.core.animation.AnimationController;
import software.bernie.geckolib.core.animation.RawAnimation;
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

import java.util.HashMap;
import java.util.Map;

/**
 * The parts of a creature whose signatures differ between the two versions: GeckoLib's animation
 * classes, synchronised data, dimensions and the first spawn. Behaviour belongs in shared subclasses.
 */
public abstract class AnimatedWaterAnimal extends WaterAnimal implements GeoEntity
{
    /** How long one animation takes to blend into the next, in ticks. */
    private static final int BLEND_TICKS = 5;
    private static final EntityDataAccessor<Float> LENGTH = SynchedEntityData.defineId(AnimatedWaterAnimal.class, EntityDataSerializers.FLOAT);
    private static final Map<String, RawAnimation> LOOPS = new HashMap<>();

    private final AnimatableInstanceCache cache = GeckoLibUtil.createInstanceCache(this);

    protected AnimatedWaterAnimal(EntityType<? extends AnimatedWaterAnimal> type, Level level)
    {
        super(type, level);
    }

    /** The full name of the animation to play now. Asked every frame, on the client only. */
    public abstract String currentAnimation();

    /** How large this individual is, as a multiple of its model and of its entity type's hitbox. */
    public abstract float sizeScale();

    /** Called once for every new individual, with what the group it spawned in shares so far. */
    protected abstract SpawnGroupData onSpawn(@Nullable SpawnGroupData group);

    protected float syncedLength()
    {
        return this.entityData.get(LENGTH);
    }

    protected void setSyncedLength(float length)
    {
        this.entityData.set(LENGTH, length);
        refreshDimensions();
    }

    @Override
    protected void defineSynchedData()
    {
        super.defineSynchedData();
        this.entityData.define(LENGTH, 0.0F);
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
        return super.finalizeSpawn(level, difficulty, reason, onSpawn(group), tag);
    }

    @Override
    public void registerControllers(AnimatableManager.ControllerRegistrar controllers)
    {
        controllers
            .add(new AnimationController<>(this, "movement", BLEND_TICKS, state -> state.setAndContinue(LOOPS.computeIfAbsent(currentAnimation(), name -> RawAnimation.begin().thenLoop(name)))));
    }

    @Override
    public AnimatableInstanceCache getAnimatableInstanceCache()
    {
        return this.cache;
    }
}

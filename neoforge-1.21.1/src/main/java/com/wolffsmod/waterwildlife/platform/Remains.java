package com.wolffsmod.waterwildlife.platform;

import software.bernie.geckolib.animatable.GeoEntity;
import software.bernie.geckolib.animatable.instance.AnimatableInstanceCache;
import software.bernie.geckolib.animation.AnimatableManager;
import software.bernie.geckolib.util.GeckoLibUtil;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.syncher.EntityDataAccessor;
import net.minecraft.network.syncher.EntityDataSerializers;
import net.minecraft.network.syncher.SynchedEntityData;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** A lifeless body drawn by GeckoLib. What differs between the two versions of it. */
public abstract class Remains extends Entity implements GeoEntity
{
    private static final EntityDataAccessor<Boolean> BARE = SynchedEntityData.defineId(Remains.class, EntityDataSerializers.BOOLEAN);

    private final AnimatableInstanceCache cache = GeckoLibUtil.createInstanceCache(this);

    protected Remains(EntityType<? extends Remains> type, Level level)
    {
        super(type, level);
    }

    /** Whether only bones are left. */
    public boolean isBare()
    {
        return this.entityData.get(BARE);
    }

    protected void setBare(boolean bare)
    {
        this.entityData.set(BARE, bare);
    }

    @Override
    protected void defineSynchedData(SynchedEntityData.Builder builder)
    {
        builder.define(BARE, false);
    }

    @Override
    protected void readAdditionalSaveData(CompoundTag tag)
    {}

    @Override
    protected void addAdditionalSaveData(CompoundTag tag)
    {}

    /** None, for it does not move. */
    @Override
    public void registerControllers(AnimatableManager.ControllerRegistrar controllers)
    {}

    @Override
    public AnimatableInstanceCache getAnimatableInstanceCache()
    {
        return this.cache;
    }
}

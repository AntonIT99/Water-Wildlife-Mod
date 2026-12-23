package com.wolffsmod.waterwildlife.platform;

import net.neoforged.neoforge.entity.PartEntity;
import org.jetbrains.annotations.Nullable;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.syncher.SynchedEntityData;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityDimensions;
import net.minecraft.world.entity.Pose;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.phys.Vec3;

/** A piece of a very long animal that can be hit and touched. One box along the axes cannot follow a whale that swims at an angle. */
public class BodyPart extends PartEntity<AnimatedWaterAnimal>
{
    private EntityDimensions size = EntityDimensions.scalable(1.0F, 1.0F);

    public BodyPart(AnimatedWaterAnimal parent)
    {
        super(parent);
        refreshDimensions();
    }

    /** Puts it here, measured from the middle of its lower side. */
    public void place(Vec3 at, double width, double height)
    {
        if (Math.abs(this.size.width() - width) > 0.01 || Math.abs(this.size.height() - height) > 0.01)
        {
            this.size = EntityDimensions.scalable((float) width, (float) height);
            refreshDimensions();
        }
        this.xo = this.xOld = getX();
        this.yo = this.yOld = getY();
        this.zo = this.zOld = getZ();
        setPos(at);
    }

    @Override
    public EntityDimensions getDimensions(Pose pose)
    {
        // Asked by the constructor of the game's class, before this one has a size.
        return this.size == null ? super.getDimensions(pose) : this.size;
    }

    @Override
    public boolean isPickable()
    {
        return getParent().canBeTouched();
    }

    @Override
    public boolean hurt(DamageSource source, float amount)
    {
        return !isInvulnerableTo(source) && getParent().hurt(source, amount);
    }

    /** The game offers items such as a name tag to living things only, which a part is not. */
    @Override
    public InteractionResult interact(Player player, InteractionHand hand)
    {
        InteractionResult result = getParent().interact(player, hand);
        return result.consumesAction() ? result : player.getItemInHand(hand).interactLivingEntity(player, getParent(), hand);
    }

    @Nullable
    @Override
    public ItemStack getPickResult()
    {
        return getParent().getPickResult();
    }

    @Override
    public boolean is(Entity entity)
    {
        return this == entity || getParent() == entity;
    }

    @Override
    public boolean shouldBeSaved()
    {
        return false;
    }

    @Override
    protected void defineSynchedData(SynchedEntityData.Builder builder)
    {}

    @Override
    protected void readAdditionalSaveData(CompoundTag tag)
    {}

    @Override
    protected void addAdditionalSaveData(CompoundTag tag)
    {}
}

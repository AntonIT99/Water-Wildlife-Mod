package com.wolffsmod.waterwildlife.platform;

import net.minecraft.core.BlockPos;
import net.minecraft.core.HolderLookup;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.Connection;
import net.minecraft.network.protocol.game.ClientboundBlockEntityDataPacket;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.entity.BlockEntityType;
import net.minecraft.world.level.block.state.BlockState;

/** What a block remembers. Everyone who can see the block knows all of it, because it is drawn from that. */
public abstract class SavedBlockEntity extends BlockEntity
{
    protected SavedBlockEntity(BlockEntityType<?> type, BlockPos pos, BlockState state)
    {
        super(type, pos, state);
    }

    protected abstract void write(CompoundTag tag, StackFormat format);

    /** Also has to forget what the tag does not name. */
    protected abstract void read(CompoundTag tag, StackFormat format);

    /** Has to be called after every change. */
    protected final void changed()
    {
        setChanged();
        if (this.level != null)
            this.level.sendBlockUpdated(this.worldPosition, getBlockState(), getBlockState(), Block.UPDATE_ALL);
    }

    /** Lets an item remember the same. The block that is placed with it knows it again. */
    public final void saveTo(ItemStack stack)
    {
        CompoundTag tag = new CompoundTag();
        if (this.level != null)
            write(tag, new StackFormat(this.level.registryAccess()));
        BlockItem.setBlockEntityData(stack, getType(), tag);
    }

    private void redraw()
    {
        if (this.level != null)
            this.level.sendBlockUpdated(this.worldPosition, getBlockState(), getBlockState(), Block.UPDATE_CLIENTS);
    }

    @Override
    protected void saveAdditional(CompoundTag tag, HolderLookup.Provider registries)
    {
        super.saveAdditional(tag, registries);
        write(tag, new StackFormat(registries));
    }

    @Override
    protected void loadAdditional(CompoundTag tag, HolderLookup.Provider registries)
    {
        super.loadAdditional(tag, registries);
        read(tag, new StackFormat(registries));
    }

    @Override
    public CompoundTag getUpdateTag(HolderLookup.Provider registries)
    {
        return saveCustomOnly(registries);
    }

    @Override
    public void onDataPacket(Connection connection, ClientboundBlockEntityDataPacket packet, HolderLookup.Provider registries)
    {
        super.onDataPacket(connection, packet, registries);
        redraw();
    }

    @Override
    public ClientboundBlockEntityDataPacket getUpdatePacket()
    {
        return ClientboundBlockEntityDataPacket.create(this);
    }
}

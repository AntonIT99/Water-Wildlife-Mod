package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Veiled anglemouth, Borstenmaul, cyclothone. One of the bristlemouths, which are more numerous than any other vertebrates. */
public class VeiledAnglemouth extends WildFish
{
    public VeiledAnglemouth(EntityType<? extends VeiledAnglemouth> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.VEILED_ANGLEMOUTH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.veiled_anglemouth.";
    }
}

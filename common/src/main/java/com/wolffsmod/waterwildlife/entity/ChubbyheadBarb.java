package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Chubbyhead barb, Dickkopfbarbe, barbeau à grosse tête. Small shoals of South African streams; males turn golden. */
public class ChubbyheadBarb extends WildFish
{
    public ChubbyheadBarb(EntityType<? extends ChubbyheadBarb> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHUBBYHEAD_BARB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.chubbyhead_barb.";
    }
}

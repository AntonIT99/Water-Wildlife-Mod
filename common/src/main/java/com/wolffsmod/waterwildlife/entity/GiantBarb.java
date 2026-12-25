package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant barb, Siamesische Riesenbarbe, barbeau géant. The largest of all carps. */
public class GiantBarb extends WildFish
{
    public GiantBarb(EntityType<? extends GiantBarb> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_BARB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_barb.";
    }
}

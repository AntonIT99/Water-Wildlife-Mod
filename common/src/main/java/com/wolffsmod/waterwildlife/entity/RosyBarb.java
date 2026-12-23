package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Rosy barb, Prachtbarbe, barbeau rosé. Males glow claret red in Indian hill streams. */
public class RosyBarb extends WildFish
{
    public RosyBarb(EntityType<? extends RosyBarb> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ROSY_BARB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.rosy_barb.";
    }
}

package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant trevally, Dickkopf-Makrele, carangue à grosse tête. */
public class GiantTrevally extends WildFish
{
    public GiantTrevally(EntityType<? extends GiantTrevally> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_TREVALLY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_trevally.";
    }
}

package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant river prawn, Rosenberggarnele, chevrette géante. Old males carry blue claws longer than themselves. */
public class GiantRiverPrawn extends WildFish
{
    public GiantRiverPrawn(EntityType<? extends GiantRiverPrawn> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_RIVER_PRAWN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_river_prawn.";
    }
}

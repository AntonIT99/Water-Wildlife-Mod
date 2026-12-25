package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic horse mackerel, Stöcker, chinchard commun. Bony scutes run along its whole side; lives in huge schools. */
public class AtlanticHorseMackerel extends WildFish
{
    public AtlanticHorseMackerel(EntityType<? extends AtlanticHorseMackerel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_HORSE_MACKEREL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_horse_mackerel.";
    }
}

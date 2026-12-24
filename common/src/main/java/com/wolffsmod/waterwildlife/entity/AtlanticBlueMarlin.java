package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic blue marlin, Blauer Marlin, makaire bleu. The largest hunter with a spear in the Atlantic. */
public class AtlanticBlueMarlin extends WildFish
{
    public AtlanticBlueMarlin(EntityType<? extends AtlanticBlueMarlin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_BLUE_MARLIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_blue_marlin.";
    }
}

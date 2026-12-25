package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Northern snakehead, Amur-Schlangenkopf, tête-de-serpent du Nord. Hunts at dawn and dusk. */
public class NorthernSnakehead extends WildFish
{
    public NorthernSnakehead(EntityType<? extends NorthernSnakehead> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NORTHERN_SNAKEHEAD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.northern_snakehead.";
    }
}

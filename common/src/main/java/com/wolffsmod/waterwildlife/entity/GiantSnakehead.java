package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant snakehead, Riesen-Schlangenkopf, tête-de-serpent géant. Breathes air and guards its red young. */
public class GiantSnakehead extends WildFish
{
    public GiantSnakehead(EntityType<? extends GiantSnakehead> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_SNAKEHEAD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_snakehead.";
    }
}

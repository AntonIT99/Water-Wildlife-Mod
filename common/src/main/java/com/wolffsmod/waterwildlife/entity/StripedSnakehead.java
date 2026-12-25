package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Striped snakehead, Gestreifter Schlangenkopf, tête-de-serpent strié. Waits among the weeds of rice fields. */
public class StripedSnakehead extends WildFish
{
    public StripedSnakehead(EntityType<? extends StripedSnakehead> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.STRIPED_SNAKEHEAD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.striped_snakehead.";
    }
}

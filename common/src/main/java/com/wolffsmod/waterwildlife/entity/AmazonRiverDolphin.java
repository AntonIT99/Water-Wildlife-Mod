package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Amazon river dolphin, Amazonasdelfin, dauphin rose de l'Amazone. Winds its way through rivers and flooded forests of South America. */
public class AmazonRiverDolphin extends WildFish
{
    public AmazonRiverDolphin(EntityType<? extends AmazonRiverDolphin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AMAZON_RIVER_DOLPHIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.amazon_river_dolphin.";
    }
}

package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bronze corydoras, Metallpanzerwels, corydoras bronze. Searches the ground in schools and darts up for air. */
public class BronzeCorydoras extends WildFish
{
    public BronzeCorydoras(EntityType<? extends BronzeCorydoras> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BRONZE_CORYDORAS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bronze_corydoras.";
    }
}

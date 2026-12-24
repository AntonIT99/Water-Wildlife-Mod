package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Green wrasse, Grüner Lippfisch, labre vert. Slender as a small pike, green or red, with rows of pearly spots. */
public class GreenWrasse extends WildFish
{
    public GreenWrasse(EntityType<? extends GreenWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREEN_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.green_wrasse.";
    }
}

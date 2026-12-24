package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blue sea dragon, Blaue Ozeanschnecke, dragon bleu. Hangs upside down under the surface and eats men o' war. */
public class BlueSeaDragon extends WildJellyfish
{
    public BlueSeaDragon(EntityType<? extends BlueSeaDragon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUE_SEA_DRAGON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blue_sea_dragon.";
    }
}

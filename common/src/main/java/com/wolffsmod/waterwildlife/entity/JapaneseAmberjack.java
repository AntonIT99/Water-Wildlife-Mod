package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Japanese amberjack, Japanische Bernsteinmakrele, sériole du Japon. Follows the shoals along the coasts of Japan. */
public class JapaneseAmberjack extends WildFish
{
    public JapaneseAmberjack(EntityType<? extends JapaneseAmberjack> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.JAPANESE_AMBERJACK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.japanese_amberjack.";
    }
}
